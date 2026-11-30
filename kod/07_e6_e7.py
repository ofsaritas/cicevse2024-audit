"""E6 (oturumlar arasi genelleme) ve E7 (ablasyon), CPU. PLAN v3 §4.

E6: test oturumu tamamen disarida; egitim = host gorevindeki diger tum oturumlar (slowloris haric).
    - 21 Aralik IDLE-CRYPTOJACKING <-> 26 Aralik idle-cryptojacking2
    - CHARGING-ICMP-FRAGMENTATION_old <-> ICMP-FRAGEMENTATION-UPDATED
    Rapor: test oturumunda dogru sinif orani (duyarlilik), benign sanilma orani, en sik yanlis sinif.
E7 (host, P-main 5 kat, LGBM): base / no_weight / zamanla-korele ozellikler cikarilmis / yalnizca HPC /
    yalnizca kernel / 15 s ve 30 s pencere; ag gorevi: DPI uygulama dagilimi eklenmis.
Cikti: results/e6_e7/metrics.csv, e6_detail.csv
"""
import argparse
import hashlib
import importlib.util
import json
import logging
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.stats import spearmanr
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
H = ROOT / "results" / "hazirlik"
OUT = ROOT / "results" / "e6_e7"
OUT.mkdir(parents=True, exist_ok=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    handlers=[logging.FileHandler(ROOT / "logs" / "07_e6_e7.log", encoding="utf-8"),
                              logging.StreamHandler(sys.stdout)])
log = logging.getLogger("E67")
_spec = importlib.util.spec_from_file_location("tree04", Path(__file__).with_name("04_tree.py"))
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)
SEED, NJ = T.SEED, T.NJ
COLS = ["exp", "variant", "model", "fold", "n_train", "n_test", "n_feat", "macro_f1", "weighted_f1", "accuracy",
        "balanced_acc", "benign_fpr", "attack_fnr", "target_recall", "frac_pred_benign"]
META = T.META
PAIRS = [("EVSE-B-IDLE-CRYPTOJACKING", "EVSE-B-idle-cryptojacking2"),
         ("EVSE-B-idle-cryptojacking2", "EVSE-B-IDLE-CRYPTOJACKING"),
         ("EVSE-B-CHARGING-ICMP-FRAGMENTATION_old", "EVSE-B-ICMP-FRAGEMENTATION-UPDATED"),
         ("EVSE-B-ICMP-FRAGEMENTATION-UPDATED", "EVSE-B-CHARGING-ICMP-FRAGMENTATION_old")]


def emit(r, path):
    pd.DataFrame([r]).reindex(columns=COLS).to_csv(path, mode="a", header=not path.exists(), index=False)
    log.info("%s %-28s %-8s f%s macroF1=%s target_recall=%s", r["exp"], r["variant"], r["model"], r["fold"],
             r.get("macro_f1"), r.get("target_recall"))


def lgbm(n_est):
    return LGBMClassifier(n_estimators=n_est, learning_rate=0.1, n_jobs=NJ, random_state=SEED, verbose=-1)


def fit_pred(name, Xtr, ytr, Xte, n_est, weighted=True):
    if name == "HybridPT":
        p, _, _ = T.hybrid_pt(Xtr, ytr, Xte, n_est)
        return p
    cls = np.array(sorted(set(ytr)))
    yi = np.searchsorted(cls, ytr)
    w = compute_sample_weight("balanced", yi) if weighted else None
    m = lgbm(n_est) if name == "LGBM" else XGBClassifier(n_estimators=n_est, max_depth=12, learning_rate=0.1,
                                                          tree_method="hist", n_jobs=NJ, random_state=SEED,
                                                          verbosity=0)
    m.fit(Xtr, yi, sample_weight=w)
    return cls[np.asarray(m.predict(Xte)).astype(int)]


def host_all():
    fw = pd.read_parquet(H / "fused_windows.parquet")
    fw = fw[fw["attack"] != "slowloris"].reset_index(drop=True)
    ev = [c for c in fw.columns if c not in META and not c.startswith(("pwr_", "net_"))]
    return fw, ev


def e6(n_est, path, models):
    fw, ev = host_all()
    det = []
    for test_s, other_s in PAIRS:
        te = (fw["session"] == test_s).to_numpy()
        tr = ~te
        keep = [c for c in ev if fw.loc[tr, c].nunique() > 1]
        Xtr, Xte = fw.loc[tr, keep].to_numpy(np.float32), fw.loc[te, keep].to_numpy(np.float32)
        ytr = fw.loc[tr, "attack"].to_numpy()
        target = fw.loc[te, "attack"].iloc[0]
        for mname in models:
            p = fit_pred(mname, Xtr, ytr, Xte, n_est)
            vc = pd.Series(p).value_counts(normalize=True)
            r = {"exp": "E6", "variant": f"test={test_s.replace('EVSE-B-', '')}", "model": mname, "fold": -1,
                 "n_train": int(tr.sum()), "n_test": int(te.sum()), "n_feat": len(keep),
                 "target_recall": round(float((p == target).mean()), 4),
                 "frac_pred_benign": round(float((p == "benign").mean()), 4)}
            emit(r, path)
            det.append({**r, "target": target, "top_preds": json.dumps(vc.head(4).round(3).to_dict()),
                        "other_session_in_train": other_s})
    pd.DataFrame(det).to_csv(OUT / "e6_detail.csv", index=False, encoding="utf-8")


def eval_folds(s, X, n_est, folds, path, variant, weighted=True, exp="E7"):
    y = s["label"].to_numpy()
    labels = sorted(set(y))
    for k in folds:
        tr, te = T.fold_masks(s, "main", k)
        keep = X.columns[X[tr].nunique(dropna=False) > 1]
        p = fit_pred("LGBM", X.loc[tr, keep].to_numpy(np.float32), y[tr], X.loc[te, keep].to_numpy(np.float32),
                     n_est, weighted)
        met, _ = T.metrics(y[te], p, labels)
        emit({"exp": exp, "variant": variant, "model": "LGBM", "fold": k, "n_train": int(tr.sum()),
              "n_test": int(te.sum()), "n_feat": len(keep), **{a: round(b, 4) for a, b in met.items()}}, path)


def time_corr_features(s, X, tr, thr=0.5):
    """Egitim katinda: oturum ici |Spearman(ozellik, win_idx)| medyani > thr olan ozellikler."""
    out = []
    sub = s[tr]
    for c in X.columns:
        rhos = []
        for _, idx in sub.groupby("session").groups.items():
            v = X.loc[idx, c]
            if v.nunique() > 2 and len(v) > 10:
                rhos.append(abs(spearmanr(v, s.loc[idx, "win_idx"]).statistic))
        if rhos and np.nanmedian(rhos) > thr:
            out.append(c)
    return out


def aggregate_windows(s, X, m):
    """Ardisik m host penceresini (oturum ici) toplayarak daha uzun pencere; eksik son grup atilir."""
    g = s["win_idx"].to_numpy() // m
    df = pd.concat([s[["session", "label", "state"]].reset_index(drop=True), X.reset_index(drop=True)], axis=1)
    df["grp"] = g
    agg = df.groupby(["session", "grp"])
    cnt = agg.size()
    Xa = agg[list(X.columns)].sum()[cnt.values == m]
    meta = agg[["label", "state"]].first()[cnt.values == m].reset_index()
    meta = meta.rename(columns={"grp": "win_idx"})
    k = 5
    meta["fold_main"] = 0
    for _, idx in meta.groupby("session").groups.items():
        n = len(idx)
        meta.loc[idx, "fold_main"] = np.minimum((np.arange(n) * k) // n, k - 1)
    return meta, Xa.reset_index(drop=True)


def e7(n_est, folds, path):
    s, X = T.load("host")
    X = X.fillna(0)
    eval_folds(s, X, n_est, folds, path, "base")
    eval_folds(s, X, n_est, folds, path, "no_sample_weight", weighted=False)
    tr0, _ = T.fold_masks(s, "main", 0)
    tcs = {thr: time_corr_features(s, X, tr0, thr) for thr in (0.5, 0.3)}   # ilk egitim katindan
    (OUT / "e7_time_correlated_features.json").write_text(json.dumps({str(k): v for k, v in tcs.items()}, indent=1),
                                                          encoding="utf-8")
    for thr, tc in tcs.items():
        log.info("zamanla korele ozellik sayisi (|rho|>%.1f): %d", thr, len(tc))
        if tc:
            eval_folds(s, X.drop(columns=tc), n_est, folds, path, f"drop_time_corr>{thr}({len(tc)})")
    txt = open(ROOT / "data" / "CICEVSE2024" / "Host Events" / "Readme.txt", encoding="utf-8").read()
    hpc = set(re.findall(r"'([^']+)'", txt.split("X_hpc")[1].split("]")[0])) | {"cpu-clock", "task-clock"}
    hcols = [c for c in X.columns if c in hpc]
    kcols = [c for c in X.columns if c not in hpc]
    eval_folds(s, X[hcols], n_est, folds, path, f"hpc_only({len(hcols)})")
    eval_folds(s, X[kcols], n_est, folds, path, f"kernel_only({len(kcols)})")
    for m in (3, 6):
        sa, Xa = aggregate_windows(s, X, m)
        eval_folds(sa, Xa, n_est, folds, path, f"window_{5 * m}s")
    # ag + DPI
    sn, N = T.load("net")
    fl = pd.read_parquet(H / "net_flows_evseb.parquet", columns=["session", "t", "attack", "application_name"])
    fw = pd.read_parquet(H / "fused_windows.parquet", columns=["session", "win_idx", "t_start", "t_end", "state",
                                                              "attack", "interface"])
    top = fl["application_name"].value_counts().head(15).index.tolist()
    rows = []
    for _, g in sn.groupby("session"):
        hw = fw[(fw.session == g.session.iloc[0])].set_index("win_idx").loc[g.win_idx]
        att, st = hw["attack"].iloc[0], hw["state"].iloc[0]
        cand = fl[(fl.attack == att)]
        for wi, r in hw.iterrows():
            f = cand[(cand.t >= r.t_start) & (cand.t < r.t_end)]["application_name"]
            vc = f.value_counts(normalize=True)
            rows.append({"session": g.session.iloc[0], "win_idx": wi,
                         **{f"dpi_{a}": float(vc.get(a, 0.0)) for a in top}})
    D = sn[["session", "win_idx"]].merge(pd.DataFrame(rows), on=["session", "win_idx"], how="left").drop(
        columns=["session", "win_idx"])
    eval_folds(sn, N.fillna(0), n_est, folds, path, "net_base", exp="E7net")
    eval_folds(sn, pd.concat([N.fillna(0), D.fillna(0)], axis=1), n_est, folds, path, "net+dpi", exp="E7net")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--parts", default="e6,e7")
    a = ap.parse_args()
    n_est = 20 if a.smoke else 300
    folds = [0] if a.smoke else list(range(5))
    path = OUT / ("metrics_smoke.csv" if a.smoke else "metrics.csv")
    if path.exists():
        path.unlink()
    info = {"script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "smoke": a.smoke,
            "started": datetime.now().isoformat(timespec="seconds")}
    if "e6" in a.parts:
        e6(n_est, path, ["LGBM", "XGB", "HybridPT"])
    if "e7" in a.parts:
        e7(n_est, folds, path)
    info["finished"] = datetime.now().isoformat(timespec="seconds")
    (OUT / ("run_info_smoke.json" if a.smoke else "run_info.json")).write_text(json.dumps(info, indent=2),
                                                                              encoding="utf-8")
    log.info("BITTI")


if __name__ == "__main__":
    main()
