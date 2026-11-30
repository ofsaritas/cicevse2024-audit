"""D1-D5: veri kusurlarinin sonuclara etkisi (PLAN v3 §4). CPU.

D1  Yayimlanan birlesik host CSV'si "oldugu gibi" (pd.read_csv) + stratified rastgele 5 kat (literaturdeki tipik kurulum):
    D1a etiketler oldugu gibi (gomulu tablo nedeniyle Backdoor satirlari Attack='0'), time sutunu dahil
    D1b D1a, time haric
    D1c bilinen etiket adlarina suzulmus (Backdoor tamamen kaybolur), time haric
    D1d birlesik CSV dogru ayristirilmis (iki blok) + etiket normalizasyonu, time haric
    Karsilastirma: ham dosyalardan ayristirdigimiz pencereler (E1: P-random / P-main) -> results/e1_e3.
D2  Metin-sirali satirlar: ardisik satir farki (lag) ozelliginin katkisi; ham gercek sira vs birlesik CSV dosya sirasi.
D3  Ag kolu akis kesme siniri: kapsanan pencerelerdeki duyarlilik x kapsama = oturum geneli etkin duyarlilik.
D4  Kopya ICMP dosyasi: akis duzeyinde tam kopya orani ve rastgele bolmede test akislarinin egitimde birebir kopyasi.
D5  macro vs weighted F1 farki (E1-E5 tablolarindan, egitim yok).
Cikti: results/d_audit/*.csv, *.json
"""
import hashlib
import importlib.util
import io
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
H = ROOT / "results" / "hazirlik"
OUT = ROOT / "results" / "d_audit"
OUT.mkdir(parents=True, exist_ok=True)
COMB = ROOT / "data" / "CICEVSE2024" / "Host Events" / "EVSE-B-HPC-Kernel-Events-Combined.csv"
NETB = ROOT / "data" / "CICEVSE2024" / "Network Traffic" / "EVSE-B" / "csv"
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    handlers=[logging.FileHandler(ROOT / "logs" / "06_audit_d.log", encoding="utf-8"),
                              logging.StreamHandler(sys.stdout)])
log = logging.getLogger("D")
_spec = importlib.util.spec_from_file_location("tree04", Path(__file__).with_name("04_tree.py"))
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)
SEED, NJ = T.SEED, T.NJ
LABS = ["State", "Attack", "Scenario", "Label", "interface"]
AMAP = {"serice-detection": "service-detection", "os-scan": "os-fingerprinting",
        "icmp-fragmentation_old": "icmp-fragmentation", "none": "benign"}
COLS = ["exp", "variant", "model", "fold", "n", "n_classes", "has_backdoor", "macro_f1", "weighted_f1", "accuracy"]


def mk(name, n_est):
    if name == "LGBM":
        return LGBMClassifier(n_estimators=n_est, learning_rate=0.1, n_jobs=NJ, random_state=SEED, verbose=-1)
    if name == "XGB":
        return XGBClassifier(n_estimators=n_est, max_depth=12, learning_rate=0.1, tree_method="hist", n_jobs=NJ,
                             random_state=SEED, verbosity=0)
    return RandomForestClassifier(n_estimators=n_est, n_jobs=NJ, random_state=SEED)


def emit(r, path):
    pd.DataFrame([r]).reindex(columns=COLS).to_csv(path, mode="a", header=not path.exists(), index=False)
    log.info("%s %s %s f%s n=%s cls=%s macroF1=%.4f wF1=%.4f", r["exp"], r["variant"], r["model"], r["fold"], r["n"],
             r["n_classes"], r["macro_f1"], r["weighted_f1"])


def cv_random(X, y, models, n_est, folds, exp, variant, path):
    X = np.nan_to_num(np.asarray(X, np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    cls = np.array(sorted(set(y)))
    yi = np.searchsorted(cls, y)
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    for k, (tr, te) in enumerate(skf.split(X, yi)):
        if k not in folds:
            continue
        for mname in models:
            m = mk(mname, n_est).fit(X[tr], yi[tr], sample_weight=compute_sample_weight("balanced", yi[tr]))
            p = np.asarray(m.predict(X[te])).astype(int)
            emit({"exp": exp, "variant": variant, "model": mname, "fold": k, "n": len(y), "n_classes": len(cls),
                  "has_backdoor": bool(any("backdoor" in c.lower() for c in cls)),
                  "macro_f1": round(f1_score(yi[te], p, average="macro"), 4),
                  "weighted_f1": round(f1_score(yi[te], p, average="weighted"), 4),
                  "accuracy": round(float((yi[te] == p).mean()), 4)}, path)


def parse_combined_proper():
    L = open(COMB, encoding="utf-8", errors="replace").read().splitlines()
    a = pd.read_csv(io.StringIO("\n".join(L[:6170])), low_memory=False)
    a = a.loc[:, ~a.columns.str.startswith("Unnamed")]
    b = pd.read_csv(io.StringIO("\n".join(L[6170:])), low_memory=False)
    b.columns = [c.replace(":", "_", 1) for c in b.columns]
    b = b.rename(columns={"Attack-Group": "Scenario"})
    a["_file_row"] = np.arange(len(a))
    b["_file_row"] = np.arange(len(b)) + 6171
    d = pd.concat([a, b], ignore_index=True).dropna(subset=["State", "Attack"]).copy()
    d["state"] = d["State"].astype(str).str.strip().str.lower()
    d["attack"] = d["Attack"].astype(str).replace(AMAP)
    d["interface"] = d["interface"].astype(str).str.strip()
    feat = [c for c in d.columns if c not in LABS + ["time", "state", "attack", "_file_row"]]
    X = d[feat].apply(pd.to_numeric, errors="coerce")
    return d.reset_index(drop=True), X.reset_index(drop=True), feat


def d1(n_est, folds, path):
    models = ["LGBM", "XGB", "RF"]
    nv = pd.read_csv(COMB, low_memory=False)
    nv = nv[nv["Attack"].notna()].reset_index(drop=True)
    y = nv["Attack"].astype(str).to_numpy()
    feat_all = [c for c in nv.columns if c not in LABS]
    Xa = nv[feat_all].apply(pd.to_numeric, errors="coerce")
    vc = pd.Series(y).value_counts()
    ok = np.isin(y, vc[vc >= 5].index)                 # 1 satirlik gomulu baslik "sinifi" CV'yi bozmasin
    (OUT / "d1_naive_label_counts.json").write_text(json.dumps(vc.to_dict(), indent=2), encoding="utf-8")
    cv_random(Xa[ok], y[ok], models, n_est, folds, "D1", "a_naive_with_time", path)
    Xb = Xa.drop(columns=["time"])
    cv_random(Xb[ok], y[ok], models, n_est, folds, "D1", "b_naive_no_time", path)
    known = ~np.isin(y, ["0", "nan"]) & ok & ~pd.Series(y).str.contains(":").to_numpy()
    cv_random(Xb[known], y[known], models, n_est, folds, "D1", "c_naive_filtered", path)
    d, X, _ = parse_combined_proper()
    cv_random(X, d["attack"].to_numpy(), models, n_est, folds, "D1", "d_combined_proper", path)


def lag_feats(X, order_key, groups):
    """X ile ayni sirada; grup icinde order_key sirasina gore onceki satira fark."""
    Xs = X.copy()
    df = pd.DataFrame({"g": groups, "o": order_key, "i": np.arange(len(X))}).sort_values(["g", "o"])
    Xo = X.iloc[df["i"].to_numpy()].to_numpy(np.float64)
    prev = np.vstack([Xo[:1], Xo[:-1]])
    first = df["g"].to_numpy() != np.roll(df["g"].to_numpy(), 1)
    prev[first] = Xo[first]
    diff = np.empty_like(Xo)
    diff[df["i"].to_numpy()] = Xo - prev
    return np.hstack([Xs.to_numpy(np.float64), diff])


def blocked(order_key, groups, k=5):
    f = np.empty(len(order_key), int)
    df = pd.DataFrame({"g": groups, "o": order_key, "i": np.arange(len(order_key))}).sort_values(["g", "o"])
    for _, sub in df.groupby("g"):
        n = len(sub)
        f[sub["i"].to_numpy()] = np.minimum((np.arange(n) * k) // n, k - 1)
    return f


def d2(n_est, folds, path):
    # gercek sira: ham ayristirilmis pencereler
    s, X = T.load("host")
    keep = X.columns[X.nunique() > 1]
    X = X[keep].fillna(0)
    y = s["label"].to_numpy()
    runs = [("raw_true_order", X, s["win_idx"].to_numpy(), s["session"].to_numpy(), y)]
    d, Xc, _ = parse_combined_proper()
    Xc = Xc[[c for c in keep if c in Xc.columns]].fillna(0)
    g = (d["state"] + "|" + d["attack"] + "|" + d["interface"]).to_numpy()
    runs.append(("combined_file_order", Xc, d["_file_row"].to_numpy(), g, d["attack"].to_numpy()))
    for name, Xr, order, grp, yy in runs:
        fold = blocked(order, grp)
        cls = np.array(sorted(set(yy)))
        yi = np.searchsorted(cls, yy)
        XL = lag_feats(Xr, order, grp)
        for k in folds:
            te = fold == k
            tr = ~te
            for feats, M in (("no_lag", Xr.to_numpy(np.float32)), ("with_lag", XL.astype(np.float32))):
                m = mk("LGBM", n_est).fit(M[tr], yi[tr], sample_weight=compute_sample_weight("balanced", yi[tr]))
                p = np.asarray(m.predict(M[te])).astype(int)
                emit({"exp": "D2", "variant": f"{name}:{feats}", "model": "LGBM", "fold": k, "n": len(yy),
                      "n_classes": len(cls), "has_backdoor": "backdoor" in cls,
                      "macro_f1": round(f1_score(yi[te], p, average="macro"), 4),
                      "weighted_f1": round(f1_score(yi[te], p, average="weighted"), 4),
                      "accuracy": round(float((yi[te] == p).mean()), 4)}, path)
    # ardisik dosya satirlarinin gercek zamanda ardisik olma orani
    hw = pd.read_parquet(H / "host_windows.parquet")
    ev = ["instructions", "cpu-cycles", "raw_syscalls_sys_enter", "sched_sched_switch", "kmem_kfree"]
    dd = d.copy()
    for e in ev:
        dd[e] = pd.to_numeric(dd[e], errors="coerce")
    adj = []
    for (st, at, it), cc in dd.groupby(["state", "attack", "interface"]):
        cc = cc.sort_values("_file_row")
        ss = hw[(hw.state == st) & (hw.attack == at) & (hw.interface == it)]
        for _, gg in ss.groupby("session"):
            key = {tuple(r): w for r, w in zip(gg[ev].values.tolist(), gg["win_idx"])}
            pos = np.array([key.get(tuple(r), -1) for r in cc[ev].values.tolist()])
            m = (pos[:-1] >= 0) & (pos[1:] >= 0)
            if m.sum() > 5:
                adj.append({"group": f"{st}|{at}|{it}", "n_pairs": int(m.sum()),
                            "frac_true_consecutive": float(((pos[1:] - pos[:-1]) == 1)[m].mean())})
    pd.DataFrame(adj).to_csv(OUT / "d2_adjacency.csv", index=False, encoding="utf-8")
    log.info("D2 ardisik satir gercek ardisik orani (medyan): %.3f", pd.DataFrame(adj)["frac_true_consecutive"].median())


def d3():
    al = pd.read_csv(H / "alignment_table.csv")
    preds = pd.concat([pd.read_parquet(p) for p in sorted((ROOT / "results" / "e1_e3" / "preds").glob("net_main_LGBM_f*.parquet"))])
    rec = preds.assign(ok=preds.y == preds.p).groupby("y")["ok"].mean().rename("recall_on_covered")
    hs = pd.read_csv(H / "host_sessions.csv")
    tot = hs[hs.group.isin(["recon", "dos"])].groupby("attack")["n_windows"].sum()
    al = al[al.attack.isin(tot.index)].copy()
    al["covered"] = (al["net_win_coverage"].fillna(0) * al["host_windows"]).round()
    cov = al.groupby("attack")["covered"].sum() / tot
    out = pd.concat([rec, cov.rename("coverage"), tot.rename("host_windows")], axis=1)
    out["effective_session_recall"] = out["recall_on_covered"].fillna(0) * out["coverage"].fillna(0)
    out.round(4).to_csv(OUT / "d3_net_coverage_recall.csv", encoding="utf-8")
    log.info("D3\n%s", out.round(3).to_string())


def d4():
    a = pd.read_csv(NETB / "EVSE-B-idle-icmp-flood.csv")
    b = pd.read_csv(NETB / "EVSE-B-charging-icmp-flood.csv")
    feat = [c for c in a.columns if c not in ("id",)]
    same_rows = int((a[feat].astype(str).values == b[feat].astype(str).values).all(axis=1).sum()) \
        if a.shape == b.shape else -1                      # NaN != NaN olmasin diye metin karsilastirmasi
    both = pd.concat([a.assign(lbl="idle"), b.assign(lbl="charging")], ignore_index=True)
    rng = np.random.default_rng(SEED)
    fr = []
    for _ in range(200):
        te = rng.random(len(both)) < 0.2
        trk = set(map(tuple, both.loc[~te, feat].astype(str).values.tolist()))
        tek = both.loc[te, feat].astype(str).values.tolist()
        fr.append(np.mean([tuple(r) in trk for r in tek]) if len(tek) else np.nan)
    res = {"n_idle": len(a), "n_charging": len(b), "identical_rows": same_rows,
           "random_split_frac_test_flows_with_exact_copy_in_train_mean": float(np.nanmean(fr)),
           "note": "idle/charging etiketi ayni akislara verildigi icin state ayrimi bu sinifta tanimsiz"}
    (OUT / "d4_duplicate_icmp.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    log.info("D4 %s", res)


def d5():
    rows = []
    for src, p, keys in ((("E1-E3"), ROOT / "results" / "e1_e3" / "metrics_fixed.csv", ["task", "protocol", "model"]),
                         (("E4-E5"), ROOT / "results" / "e4_e5" / "metrics_fixed.csv", ["exp", "variant", "model"])):
        m = pd.read_csv(p)
        m = m[~m["model"].astype(str).str.startswith("LEAK")]
        g = m.groupby(keys)[["macro_f1", "weighted_f1", "accuracy"]].mean().reset_index()
        g["gap_weighted_minus_macro"] = g["weighted_f1"] - g["macro_f1"]
        g.insert(0, "source", src)
        rows.append(g)
    out = pd.concat(rows, ignore_index=True)
    out.round(4).to_csv(OUT / "d5_macro_vs_weighted.csv", index=False, encoding="utf-8")
    log.info("D5 gap ozet: min=%.3f medyan=%.3f max=%.3f", out.gap_weighted_minus_macro.min(),
             out.gap_weighted_minus_macro.median(), out.gap_weighted_minus_macro.max())


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--parts", default="d1,d2,d3,d4,d5")
    a = ap.parse_args()
    n_est = 20 if a.smoke else 300
    folds = [0] if a.smoke else list(range(5))
    path = OUT / ("metrics_smoke.csv" if a.smoke else "metrics.csv")
    if path.exists():
        path.unlink()
    info = {"script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "smoke": a.smoke,
            "started": datetime.now().isoformat(timespec="seconds")}
    for part in a.parts.split(","):
        {"d1": lambda: d1(n_est, folds, path), "d2": lambda: d2(n_est, folds, path), "d3": d3, "d4": d4,
         "d5": d5}[part]()
    info["finished"] = datetime.now().isoformat(timespec="seconds")
    (OUT / ("run_info_smoke.json" if a.smoke else "run_info.json")).write_text(json.dumps(info, indent=2),
                                                                              encoding="utf-8")
    log.info("BITTI")


if __name__ == "__main__":
    main()
