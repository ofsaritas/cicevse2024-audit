"""R4-R5: literatur kurulumlarinin genisletilmis yeniden uretimi (akademik/ denetiminden tasinan sorular).

R4  Akis duzeyi ag (Joglekar NIDS / BAROP ag kurulumu): EVSE-B NFStream akislari, saldiri turu (>= MIN_FLOWS akisli
    siniflar). Her oturumdan zaman sirasinda esit aralikli en fazla CAP akis (ilk N satir DEGIL).
    Ozellik kumeleri: behav (02c ozellik listesi) | +ports (src_port, dst_port) | +ports+ip (IP son oktetleri) |
    +ports+ip+ts (ayrica ilk gorulme zamani); literaturde siklikla birakilan kimlik alanlari.
    Protokoller: rand = stratified rastgele 5 kat; temp = oturum ici 5 zaman blogu + PURGE_FLOW_S purge;
    chrono = her oturumda ilk %80 egitim, son %20 test (+ purge).
R5  Guc satirlari (115.298): 7 sinif ve BAROP'un 4 grubu (GROUP). num+state ozellikleri (R1 ile ayni).
    Ozellik kumeleri: num+state (R1) | num+state+roll5 (oturum ici son 5 ornegin ort/std'si).
    Protokoller: rand, temp (R1 ile ayni, 5 s purge) ve chrono (oturum basina son %20).
    Benign FPR = benign orneklerden benign disi tahmin edilenlerin orani.
Istatistik: tahminler birlestirilir; kume bootstrap %95 GA (B=2000), kume ~1 dk; eslesmis farklar 11_stats.pair ile.
Cikti: results/repro_ext/metrics.csv, perclass.csv, ci.csv, pairs.csv, preds/*.parquet, run_info.json
Kullanim: python -I -X utf8 kod/14_repro_ext.py [--parts r4 r5] [--smoke]
"""
import argparse
import hashlib
import importlib.util
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
H = ROOT / "results" / "hazirlik"
OUT = ROOT / "results" / "repro_ext"
SRC = ROOT / "data" / "CICEVSE2024" / "Network Traffic" / "EVSE-B" / "csv"
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    handlers=[logging.FileHandler(ROOT / "logs" / "14_repro_ext.log", encoding="utf-8"),
                              logging.StreamHandler(sys.stdout)])
log = logging.getLogger("repro_ext")


def _imp(name, fname):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(fname))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


R = _imp("repro13", "13_repro_lit.py")
N = _imp("net02c", "02c_net_flows.py")
S = _imp("stats11", "11_stats.py")
SEED, K = R.SEED, R.K
CAP = 10000            # oturum basina en fazla akis
MIN_FLOWS = 500        # icmp-flood (30) ve icmp-fragmentation (12) disarida
PURGE_FLOW_S = 1.0
CHRONO_TEST = 0.2
NONFEAT = {"session", "t", "t_last", "state", "interface", "attack", "from_attacker"}
COLS = ["exp", "protocol", "features", "label_set", "model", "fold", "seed", "n_train", "n_test", "n_classes",
        "fit_s", "accuracy", "macro_f1", "weighted_f1", "benign_fpr"]


def metrics(y, p, labels):
    r = {"accuracy": accuracy_score(y, p), "macro_f1": f1_score(y, p, average="macro"),
         "weighted_f1": f1_score(y, p, average="weighted")}
    if "benign" in labels:
        b = y == list(labels).index("benign")
        r["benign_fpr"] = float((p[b] != y[b]).mean()) if b.any() else np.nan
    return {k: round(float(v), 4) for k, v in r.items()}


def emit(row):
    path = OUT / "metrics.csv"
    pd.DataFrame([row]).reindex(columns=COLS).to_csv(path, mode="a", header=not path.exists(), index=False)
    log.info("%s %s %s %s %s f%s n_te=%s acc=%.4f macroF1=%.4f", row["exp"], row["protocol"], row["features"],
             row["label_set"], row["model"], row["fold"], row["n_test"], row["accuracy"], row["macro_f1"])


def chrono_masks(order, groups, gap):
    """Her grupta ilk %80 egitim, son %20 test; test baslangicina gap mesafedeki egitim ornekleri atilir."""
    q = pd.Series(order).groupby(groups).rank(method="first", pct=True).to_numpy()
    te = q > 1 - CHRONO_TEST
    tr = ~te & ~R.purge_mask(order, groups, te, gap)
    return tr, te


def run_protocols(exp, X_sets, y, labels, order, groups, cl, label_set, models, n_est, purge, ks):
    rf = np.empty(len(y), int)
    for k, (_, te) in enumerate(StratifiedKFold(K, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y)):
        rf[te] = k
    folds = {"rand": rf, "temp": R.blocks(order, groups)}
    keys = pd.DataFrame({"session": groups, "win_idx": np.arange(len(y))})
    for fname, X in X_sets.items():
        for mname in models:
            for proto in ("rand", "temp", "chrono"):
                P = np.full(len(y), -1)
                if proto == "chrono":
                    tr, te = chrono_masks(order, groups, purge)
                    splits = [(0, tr, te)]
                else:
                    splits = []
                    for k in ks:
                        te = folds[proto] == k
                        tr = ~te & ~R.purge_mask(order, groups, te, purge) if proto == "temp" else ~te
                        splits.append((k, tr, te))
                for k, tr, te in splits:
                    p, fit_s = R.fit_tree(mname, n_est, SEED, X, y, tr, te)
                    P[te] = p
                    emit({"exp": exp, "protocol": proto, "features": fname, "label_set": label_set, "model": mname,
                          "fold": k, "seed": SEED, "n_train": int(tr.sum()), "n_test": int(te.sum()),
                          "n_classes": len(labels), "fit_s": round(fit_s, 2), **metrics(y[te], p, labels)})
                m = P >= 0
                if proto != "chrono":
                    emit({"exp": exp, "protocol": proto, "features": fname, "label_set": label_set, "model": mname,
                          "fold": "pooled", "seed": SEED, "n_train": np.nan, "n_test": int(m.sum()),
                          "n_classes": len(labels), "fit_s": np.nan, **metrics(y[m], P[m], labels)})
                lab = np.asarray(labels)
                pd.DataFrame({"session": keys["session"][m].to_numpy(), "win_idx": keys["win_idx"][m].to_numpy(),
                              "y": lab[y[m]], "p": lab[P[m]], "cl": cl[m]}).to_parquet(
                    OUT / "preds" / f"{exp}_{label_set}_{proto}_{fname}_{mname}.parquet", index=False)


# ---------------------------------------------------------------- R4: akis duzeyi ag
def r4_data(smoke):
    fl = pd.read_parquet(H / "net_flows_evseb.parquet")
    feat = [c for c in fl.columns if c not in NONFEAT and c not in N.DPI_COLS]
    ids = []
    for p in sorted(SRC.glob("*.csv")):            # 02c ile ayni dosya sirasi; satir sirasi korunur
        if p.name in N.DUPLICATE_DROP:
            continue
        d = pd.read_csv(p, usecols=["src_ip", "dst_ip", "src_port", "dst_port", "bidirectional_first_seen_ms"],
                        low_memory=False)
        ids.append(d)
    ids = pd.concat(ids, ignore_index=True)
    assert len(ids) == len(fl), (len(ids), len(fl))
    fl = pd.concat([fl.reset_index(drop=True), ids], axis=1)
    vc = fl["attack"].value_counts()
    fl = fl[fl["attack"].isin(vc[vc >= MIN_FLOWS].index)]
    cap = 500 if smoke else CAP
    fl = fl.sort_values(["session", "t"], kind="stable")
    parts = []
    for _, g in fl.groupby("session", sort=False):
        idx = np.unique(np.linspace(0, len(g) - 1, min(cap, len(g))).round().astype(int))
        parts.append(g.iloc[idx])
    fl = pd.concat(parts, ignore_index=True)
    for c in ("src_ip", "dst_ip"):
        fl[c + "_oct"] = pd.to_numeric(fl[c].astype(str).str.split(".").str[-1], errors="coerce").fillna(-1)
    base = fl[feat].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy(np.float32)
    ports = fl[["src_port", "dst_port"]].to_numpy(np.float32)
    ip = fl[["src_ip_oct", "dst_ip_oct"]].to_numpy(np.float32)
    ts = fl[["bidirectional_first_seen_ms"]].to_numpy(np.float64).astype(np.float32)
    X_sets = {"behav": base, "+ports": np.hstack([base, ports]), "+ports+ip": np.hstack([base, ports, ip]),
              "+ports+ip+ts": np.hstack([base, ports, ip, ts])}
    labels = np.array(sorted(fl["attack"].unique()))
    y = np.searchsorted(labels, fl["attack"].to_numpy())
    tsec = (fl["t"] - fl["t"].min()).dt.total_seconds().to_numpy()
    sess = fl["session"].to_numpy()
    cl = (fl["session"] + "|" + (tsec // 60).astype(int).astype(str)).to_numpy()
    log.info("R4: %d akis, %d oturum, %d sinif, %d davranis ozelligi", len(y), fl["session"].nunique(), len(labels),
             len(feat))
    return X_sets, y, labels, tsec, sess, cl


def r4(n_est, smoke):
    X_sets, y, labels, tsec, sess, cl = r4_data(smoke)
    run_protocols("R4", X_sets, y, labels, tsec, sess, cl, "attack", ("LGBM", "XGB"), n_est, PURGE_FLOW_S,
                  [0] if smoke else range(K))


# ---------------------------------------------------------------- R5: guc 7 sinif ve 4 grup
def r5(n_est, smoke):
    ps, _, tsec, cl, feats, _ = R.r1_data(smoke)
    # +roll5: oturum ici zaman sirasinda son 5 ornegin ortalama/std'si (literaturde ve akademik/'te kullanilan
    # kayan pencere ozellikleri). Bolmeden ONCE hesaplanir; rastgele bolmede komsu ornekler bilgi paylasir.
    o = ps.sort_values(["session", "t"], kind="stable")
    g = o.groupby("session")[R.PWR]
    roll = pd.concat([g.rolling(5, min_periods=1).mean().reset_index(level=0, drop=True).add_suffix("_m5"),
                      g.rolling(5, min_periods=1).std().reset_index(level=0, drop=True).fillna(0).add_suffix("_s5")],
                     axis=1).loc[ps.index]
    X = {"num+state": feats["num+state"], "num+state+roll5": np.hstack([feats["num+state"],
                                                                        roll.to_numpy(np.float32)])}
    sess = ps["session"].to_numpy()
    for label_set, col in (("7class", ps["attack"]), ("4group", ps["group"].replace({"none": "benign"}))):
        labels = np.array(sorted(col.unique()))
        y = np.searchsorted(labels, col.to_numpy())
        run_protocols("R5", X, y, labels, tsec, sess, cl, label_set, ("LGBM", "XGB"), n_est, R.PURGE_S,
                      [0] if smoke else range(K))


# ---------------------------------------------------------------- GA'lar, sinif F1, eslesmis farklar
def summarize():
    rng = np.random.default_rng(SEED)
    rows, pcs, preds = [], [], {}
    for f in sorted((OUT / "preds").glob("*.parquet")):
        d = pd.read_parquet(f)
        preds[f.stem] = d
        labels = sorted(set(d["y"]) | set(d["p"]))
        cls = d["cl"].unique()
        tp, fp, fn = S.counts(d, labels, cls)
        W = S.boot_w(len(cls), rng)
        mf = S.macro(W @ tp, W @ fp, W @ fn)
        point = float(S.macro(tp.sum(0), fp.sum(0), fn.sum(0)))
        assert abs(point - f1_score(d["y"], d["p"], average="macro", labels=sorted(d["y"].unique()))) < 1e-9
        b = d["y"] == "benign"
        rows.append({"run": f.stem, "n": len(d), "n_clusters": len(cls), "macro_f1": round(point, 4),
                     "macro_lo": round(float(np.percentile(mf, 2.5)), 4),
                     "macro_hi": round(float(np.percentile(mf, 97.5)), 4),
                     "accuracy": round(float((d["y"] == d["p"]).mean()), 4),
                     "benign_fpr": round(float((d.loc[b, "p"] != "benign").mean()), 4) if b.any() else np.nan})
        ys = sorted(d["y"].unique())
        for c, v in zip(ys, f1_score(d["y"], d["p"], average=None, labels=ys)):
            pcs.append({"run": f.stem, "class": c, "f1": round(float(v), 4), "support": int((d["y"] == c).sum())})
    pd.DataFrame(rows).to_csv(OUT / "ci.csv", index=False)
    pd.DataFrame(pcs).to_csv(OUT / "perclass.csv", index=False)
    # eslesmis farklar: ayni ornekler uzerinde (session, win_idx = satir no)
    pr = []

    def add(a, b, what):
        """11_stats.pair ile ayni; kume = kayitli ~1 dk kumesi (pair'in win_idx//12 kumesi burada satir no olurdu)."""
        if a not in preds or b not in preds:
            return
        m = preds[a].merge(preds[b][["session", "win_idx", "p"]], on=["session", "win_idx"], suffixes=("_a", "_b"))
        labels = sorted(set(m["y"]))
        cl = m["cl"].unique()
        A = S.counts(m.rename(columns={"p_a": "p"}), labels, cl)
        Bc = S.counts(m.rename(columns={"p_b": "p"}), labels, cl)
        point = float(S.macro(*(x.sum(0) for x in A)) - S.macro(*(x.sum(0) for x in Bc)))
        W = S.boot_w(len(cl), rng)
        bs = S.macro(*(W @ x for x in A)) - S.macro(*(W @ x for x in Bc))
        lo, hi = np.percentile(bs, [2.5, 97.5])
        pr.append({"a": a, "b": b, "what": what, "n": len(m), "n_clusters": len(cl), "delta": round(point, 4),
                   "lo": round(float(lo), 4), "hi": round(float(hi), 4)})

    for m in ("LGBM", "XGB"):
        for proto in ("rand", "temp", "chrono"):
            add(f"R4_attack_{proto}_+ports_{m}", f"R4_attack_{proto}_behav_{m}", "port shortcut")
            add(f"R4_attack_{proto}_+ports+ip_{m}", f"R4_attack_{proto}_behav_{m}", "port+ip shortcut")
            add(f"R4_attack_{proto}_+ports+ip+ts_{m}", f"R4_attack_{proto}_behav_{m}", "port+ip+timestamp shortcut")
            if proto != "rand":
                add(f"R4_attack_rand_behav_{m}", f"R4_attack_{proto}_behav_{m}", "random-split inflation")
        for ls in ("7class", "4group"):
            for fs in ("num+state", "num+state+roll5"):
                add(f"R5_{ls}_rand_{fs}_{m}", f"R5_{ls}_temp_{fs}_{m}", "random-split inflation")
    pd.DataFrame(pr).to_csv(OUT / "pairs.csv", index=False)
    log.info("GA: %d kosu, eslesmis fark: %d", len(rows), len(pr))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="+", default=["r4", "r5"])
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    global OUT
    if a.smoke:
        OUT = OUT.with_name("repro_ext_smoke")
    (OUT / "preds").mkdir(parents=True, exist_ok=True)
    exps = [p.upper() for p in a.parts]               # yalnizca kosulan parcalarin eski ciktilari silinir
    for e in exps:
        for f in (OUT / "preds").glob(f"{e}_*.parquet"):
            f.unlink()
    mpath = OUT / "metrics.csv"
    if mpath.exists():
        old = pd.read_csv(mpath)
        old = old[~old["exp"].isin(exps)]
        if len(old):
            old.to_csv(mpath, index=False)
        else:
            mpath.unlink()
    n_est = 20 if a.smoke else 300
    info = {"started": datetime.now().isoformat(timespec="seconds"), "args": vars(a), "n_est": n_est, "seed": SEED,
            "cap_per_session": CAP, "min_flows": MIN_FLOWS, "purge_flow_s": PURGE_FLOW_S, "purge_power_s": R.PURGE_S,
            "chrono_test": CHRONO_TEST, "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    if "r5" in a.parts:
        r5(n_est, a.smoke)
    if "r4" in a.parts:
        r4(n_est, a.smoke)
    summarize()
    info["finished"] = datetime.now().isoformat(timespec="seconds")
    (OUT / f"run_info_{'_'.join(a.parts)}.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
