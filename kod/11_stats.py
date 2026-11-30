"""Istatistiksel kesinlestirme: kume bootstrap %95 GI (macro-F1), eslesmis Delta GI ve McNemar.

Pencereler oturum ici otokorelasyonlu oldugundan bootstrap birimi = kume (oturum | win_idx // 12, ~1 dk).
Her kume icin sinif bazinda TP/FP/FN sayilari onceden hesaplanir; yeniden ornekte toplanir ve macro-F1 hesaplanir.
Eslesmis karsilastirma: iki model ayni pencerelerde (oturum, win_idx) -> ayni kume ornegiyle Delta.
McNemar (exact/binom veya sureklilik duzeltmeli ki-kare): pencere bagimsizligi varsayar -> anti-konservatif; ikincil.
P-main ve P-random tahminleri her pencereyi tam bir kez test ettiginden kat birlestirme (pooling) yapilir.
Cikti: results/stats/ci.csv, pairs.csv, summary.md
"""
import glob
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, chi2

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
OUT = R / "stats"
OUT.mkdir(exist_ok=True)
B = 2000
SEED = 42
CLUSTER_W = 12


def pooled(pattern):
    fs = sorted(glob.glob(str(pattern)))
    if not fs:
        return None
    d = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    return d.drop_duplicates(["session", "win_idx"]) if d.duplicated(["session", "win_idx"]).any() else d


def counts(d, labels, clusters):
    """Kume x sinif TP, FP, FN matrisleri."""
    li = {c: i for i, c in enumerate(labels)}
    ci = pd.Index(clusters).get_indexer(d["cl"])
    C, K = len(clusters), len(labels)
    tp, fp, fn = (np.zeros((C, K)) for _ in range(3))
    yv = d["y"].map(li).to_numpy()
    pv = d["p"].map(li).fillna(-1).astype(int).to_numpy()
    ok = yv == pv
    np.add.at(tp, (ci[ok], yv[ok]), 1)
    np.add.at(fn, (ci[~ok], yv[~ok]), 1)
    m = (~ok) & (pv >= 0)
    np.add.at(fp, (ci[m], pv[m]), 1)
    return tp, fp, fn


def macro(tp, fp, fn):
    den = 2 * tp + fp + fn
    f1 = np.where(den > 0, 2 * tp / np.where(den > 0, den, 1), 0.0)
    present = (tp + fn) > 0                       # yalnizca testte bulunan siniflar (sklearn labels=... ile ayni)
    return (f1 * present).sum(-1) / np.maximum(present.sum(-1), 1)


def prep(d):
    d = d.copy()
    d["cl"] = d["session"].astype(str) + "|" + (d["win_idx"] // CLUSTER_W).astype(str)
    return d


def boot_w(n_cl, rng):
    """B x C carpim matrisi: her yeniden ornekte kumenin kac kez secildigi (bellek dostu)."""
    idx = rng.integers(0, n_cl, size=(B, n_cl))
    W = np.zeros((B, n_cl), dtype=np.float32)
    np.add.at(W, (np.repeat(np.arange(B), n_cl), idx.ravel()), 1)
    return W


def ci_single(d, labels, rng):
    d = prep(d)
    cl = d["cl"].unique()
    tp, fp, fn = counts(d, labels, cl)
    point = float(macro(tp.sum(0), fp.sum(0), fn.sum(0)))
    W = boot_w(len(cl), rng)
    bs = macro(W @ tp, W @ fp, W @ fn)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return point, float(lo), float(hi), len(d), len(cl)


def mcnemar(a_ok, b_ok):
    n01 = int((a_ok & ~b_ok).sum())
    n10 = int((~a_ok & b_ok).sum())
    if n01 + n10 == 0:
        return n01, n10, 1.0
    if n01 + n10 < 50:
        return n01, n10, float(binomtest(n01, n01 + n10, 0.5).pvalue)
    stat = (abs(n01 - n10) - 1) ** 2 / (n01 + n10)
    return n01, n10, float(chi2.sf(stat, 1))


def pair(da, db, labels, rng):
    """Ayni pencerelerde A - B: eslesmis kume bootstrap Delta macro-F1 ve McNemar."""
    m = prep(da).merge(db[["session", "win_idx", "p"]], on=["session", "win_idx"], suffixes=("_a", "_b"))
    cl = m["cl"].unique()
    A = counts(m.rename(columns={"p_a": "p"}), labels, cl)
    Bc = counts(m.rename(columns={"p_b": "p"}), labels, cl)
    point = float(macro(*(x.sum(0) for x in A)) - macro(*(x.sum(0) for x in Bc)))
    W = boot_w(len(cl), rng)
    bs = macro(*(W @ x for x in A)) - macro(*(W @ x for x in Bc))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    n01, n10, p = mcnemar((m.y == m.p_a).to_numpy(), (m.y == m.p_b).to_numpy())
    return {"n": len(m), "n_clusters": len(cl), "delta": round(point, 4), "lo": round(float(lo), 4),
            "hi": round(float(hi), 4), "p_boot_two_sided": round(float(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))), 4),
            "mcnemar_a_right_b_wrong": n01, "mcnemar_a_wrong_b_right": n10, "mcnemar_p": p}


def main():
    rng = np.random.default_rng(SEED)
    host_labels = sorted(pd.read_parquet(R / "hazirlik" / "split_host.parquet")["label"].unique())
    ci_rows, pair_rows = [], []

    def add_ci(group, name, d, labels):
        if d is None:
            return
        pt, lo, hi, n, ncl = ci_single(d, labels, rng)
        ci_rows.append({"group": group, "name": name, "macro_f1": round(pt, 4), "lo": round(lo, 4),
                        "hi": round(hi, 4), "n": n, "n_clusters": ncl})

    def add_pair(group, a_name, b_name, da, db, labels):
        if da is None or db is None:
            return
        pair_rows.append({"group": group, "A": a_name, "B": b_name, **pair(da, db, labels, rng)})

    # --- E1 (host, power, net) ---
    P = {}
    for task in ("host", "power", "net"):
        for proto in ("main", "random"):
            for f in sorted(set(Path(x).name.rsplit("_f", 1)[0] for x in glob.glob(str(R / "e1_e3" / "preds" / f"{task}_{proto}_*.parquet")))):
                model = f.split(f"{task}_{proto}_")[1]
                P[(task, proto, model)] = pooled(R / "e1_e3" / "preds" / f"{f}_f*.parquet")
    for (task, proto, model), d in P.items():
        labels = host_labels if task == "host" else sorted(d["y"].unique())
        add_ci(f"E1_{task}_{proto}", model, d, labels)
    for proto in ("main", "random"):
        for a, b in (("LGBM", "XGB"), ("LGBM", "HybridPT"), ("HybridPT", "XGB"), ("HybridPT", "DT"), ("LGBM", "CAT"),
                     ("LGBM", "RF")):
            add_pair(f"E1_host_{proto}", a, b, P.get(("host", proto, a)), P.get(("host", proto, b)), host_labels)
    for model in ("DT", "RF", "ET", "XGB", "LGBM", "CAT", "HybridPT"):
        add_pair("E1_inflation_host(random-main)", model + "@random", model + "@main", P.get(("host", "random", model)),
                 P.get(("host", "main", model)), host_labels)

    # --- DL (tohum bazinda) ---
    for proto in ("main", "random"):
        for model in ("MLP", "CNN1D", "GRU", "TCN", "CNN-LSTM"):
            for seed in (0, 1, 2):
                d = pooled(R / "dl" / "preds" / f"host_{proto}_{model}_f*_s{seed}.parquet")
                add_ci(f"DL_host_{proto}", f"{model}_s{seed}", d, host_labels)
                if proto == "main":
                    add_pair("DL_vs_LGBM_host_main", f"{model}_s{seed}", "LGBM", d, P.get(("host", "main", "LGBM")),
                             host_labels)
                else:
                    dm = pooled(R / "dl" / "preds" / f"host_main_{model}_f*_s{seed}.parquet")
                    add_pair("DL_inflation_host(random-main)", f"{model}_s{seed}@random", f"{model}_s{seed}@main", d, dm,
                             host_labels)

    # --- E4 / E5 (yeniden kosu, tahminli) ---
    E = R / "e4_e5" / "preds"
    for fam in ("HybridPT", "LGBM"):
        da = pooled(E / f"E4_a_{fam}_f*.parquet")
        add_ci("E4_host_main", f"{fam}_a", da, host_labels)
        for v in ("b", "c", "d", "e"):
            dv = pooled(E / f"E4_{v}_{fam}_f*.parquet")
            add_ci("E4_host_main", f"{fam}_{v}", dv, host_labels)
            add_pair("E4_variant_vs_a", f"{fam}_{v}", f"{fam}_a", dv, da, host_labels)
        for direc in ("idle_to_charging", "charging_to_idle"):
            ta = pooled(E / f"E4T_{direc}_a_{fam}_f-1.parquet")
            te_ = pooled(E / f"E4T_{direc}_e_{fam}_f-1.parquet")
            if ta is not None:
                lab = sorted(ta["y"].unique())
                add_ci(f"E4T_{direc}", f"{fam}_a", ta, lab)
                add_ci(f"E4T_{direc}", f"{fam}_e", te_, lab)
                add_pair(f"E4T_{direc}", f"{fam}_e", f"{fam}_a", te_, ta, lab)
    for exp, srcs in (("E5_hostpluspwr", ("host", "pwr", "hostpluspwr")), ("E5_hostplusnet", ("host", "net", "hostplusnet"))):
        for fam in ("LGBM", "XGB"):
            ds = {s_: pooled(E / f"{exp}_{s_}_{fam}_f*.parquet") for s_ in srcs}
            lab = sorted(ds["host"]["y"].unique()) if ds["host"] is not None else None
            for s_, d in ds.items():
                add_ci(exp, f"{fam}_{s_}", d, lab)
            add_pair(exp, f"{fam}_{srcs[2]}", f"{fam}_host", ds[srcs[2]], ds["host"], lab)

    # --- Duyarlilik: _old haric ---
    S = R / "sens_old" / "preds"
    sens = {}
    for proto in ("main", "random"):
        for model in ("DT", "RF", "ET", "XGB", "LGBM", "HybridPT"):
            d = pooled(S / f"host_{proto}_{model}_f*.parquet")
            sens[(proto, model)] = d
            add_ci(f"SENS_no_old_host_{proto}", model, d, host_labels)
    for a, b in (("LGBM", "XGB"), ("LGBM", "HybridPT"), ("HybridPT", "XGB")):
        add_pair("SENS_no_old_host_main", a, b, sens.get(("main", a)), sens.get(("main", b)), host_labels)

    ci = pd.DataFrame(ci_rows)
    pr = pd.DataFrame(pair_rows)
    ci.to_csv(OUT / "ci.csv", index=False, encoding="utf-8")
    pr.to_csv(OUT / "pairs.csv", index=False, encoding="utf-8")
    (OUT / "run_info.json").write_text(json.dumps({
        "B": B, "seed": SEED, "cluster": f"session|win_idx//{CLUSTER_W}",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "created": datetime.now().isoformat(timespec="seconds")}, indent=2), encoding="utf-8")
    print(ci.to_string(index=False))
    print(pr.to_string(index=False))


if __name__ == "__main__":
    main()
