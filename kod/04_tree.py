"""E1-E3: agac tabanli tek kaynak baselinelari ve Hybrid-PT (host, State'ten habersiz), CPU.

E1: ayni modeller P-random ve P-main (oturum ici zamansal blok + purge) altinda -> sisirme (Delta macro-F1)
E2: DT, RF, ExtraTrees, XGBoost, LightGBM, CatBoost; gorevler host / power / net
E3: Hybrid-PT (Stage-1 DT benign/saldiri, Stage-2 XGBoost saldiri turu; ters-frekans sample_weight; SMOTE yok)
Sizinti denetimleri: yalnizca win_idx / t_rel ile DT.
Hiperparametreler sabit (ayar yok); referans: ../kod/07b_hybrid_tree_xgboost.py (DT max_depth=30 balanced;
XGB 300 agac, derinlik 12, lr 0.1). Egitimde val kullanilmaz (ayar yapilmadigi icin egitim = test disi bloklar).
Cikti: results/e1_e3/metrics.csv, per_class.jsonl, preds/*.parquet, run_info.json
Kullanim: python -I kod/04_tree.py [--smoke]
"""
import argparse
import hashlib
import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
H = ROOT / "results" / "hazirlik"
OUT = ROOT / "results" / "e1_e3"
(OUT / "preds").mkdir(parents=True, exist_ok=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    handlers=[logging.FileHandler(ROOT / "logs" / "04_tree.log", encoding="utf-8"),
                              logging.StreamHandler(sys.stdout)])
log = logging.getLogger("tree")

SEED = 42
PURGE = 1          # test blogunun her iki yanindan atilan pencere sayisi (P-main)
# Sabit CSV sutun sirasi (anahtar kumesi farkli satirlar kaymasin diye; bkz. 99_fix_metrics_csv.py)
COLS = ["task", "protocol", "fold", "model", "n_train", "n_test", "n_feat", "fit_s", "pred_ms_per_win_batch",
        "macro_f1", "weighted_f1", "accuracy", "balanced_acc", "benign_fpr", "attack_fnr"]
NJ = 12            # CPU is parcacigi (16 cekirdekten)
META = {"session", "state", "attack", "group", "interface", "win_idx", "t_start", "t_end", "t_rel", "has_pwr",
        "has_net", "label", "fold_main", "fold_random", "q_mux_pct_median", "q_n_events", "w", "pwr_n"}


def models(n_est):
    return {
        "DT": lambda: DecisionTreeClassifier(max_depth=30, random_state=SEED),
        "RF": lambda: RandomForestClassifier(n_estimators=n_est, n_jobs=NJ, random_state=SEED),
        "ET": lambda: ExtraTreesClassifier(n_estimators=n_est, n_jobs=NJ, random_state=SEED),
        "XGB": lambda: XGBClassifier(n_estimators=n_est, max_depth=12, learning_rate=0.1, tree_method="hist",
                                     n_jobs=NJ, random_state=SEED, verbosity=0),
        "LGBM": lambda: LGBMClassifier(n_estimators=n_est, learning_rate=0.1, n_jobs=NJ, random_state=SEED,
                                       verbose=-1),
        "CAT": lambda: CatBoostClassifier(iterations=n_est, depth=8, learning_rate=0.1, thread_count=NJ,
                                          random_seed=SEED, verbose=False),
    }


def load(task):
    if task == "host":
        s = pd.read_parquet(H / "split_host.parquet")
        fw = pd.read_parquet(H / "fused_windows.parquet")
        ev = [c for c in fw.columns if c not in META and not c.startswith(("pwr_", "net_"))]
        X = s[["session", "win_idx"]].merge(fw[["session", "win_idx"] + ev], on=["session", "win_idx"], how="left")
        assert len(X) == len(s)
        return s, X[ev]
    if task == "power":
        s = pd.read_parquet(H / "split_power.parquet")
        return s, s[[c for c in s.columns if c.startswith("pwr_") and c != "pwr_n"]]
    if task == "net":
        s = pd.read_parquet(H / "split_net.parquet")
        fw = pd.read_parquet(H / "fused_windows.parquet")
        nc = [c for c in fw.columns if c.startswith("net_")]
        X = s[["session", "win_idx"]].merge(fw[["session", "win_idx"] + nc], on=["session", "win_idx"], how="left")
        return s, X[nc]
    raise ValueError(task)


def fold_masks(s, protocol, k):
    if protocol == "random":
        te = (s["fold_random"] == k).values
        return ~te, te
    te = (s["fold_main"] == k).values
    tr = ~te
    # purge: test blogunun sinirlarina PURGE pencere mesafedeki egitim pencerelerini at (oturum bazinda)
    lo = s[te].groupby("session")["win_idx"].min()
    hi = s[te].groupby("session")["win_idx"].max()
    l = s["session"].map(lo)
    h = s["session"].map(hi)
    near = l.notna() & (s["win_idx"] >= l - PURGE) & (s["win_idx"] <= h + PURGE)
    return tr & ~near.values, te


def metrics(y, p, labels, benign="benign"):
    out = {"macro_f1": f1_score(y, p, average="macro", labels=labels, zero_division=0),
           "weighted_f1": f1_score(y, p, average="weighted", labels=labels, zero_division=0),
           "accuracy": accuracy_score(y, p), "balanced_acc": balanced_accuracy_score(y, p)}
    if benign in labels:
        b = (y == benign)
        out["benign_fpr"] = float(((p != benign) & b).sum() / max(b.sum(), 1))   # benign'in saldiri sanilma orani
        a = ~b
        out["attack_fnr"] = float(((p == benign) & a).sum() / max(a.sum(), 1))
    pc = f1_score(y, p, average=None, labels=labels, zero_division=0)
    return out, dict(zip(labels, map(float, pc)))


def prep(Xtr, Xte):
    keep = Xtr.columns[Xtr.nunique(dropna=False) > 1]
    return Xtr[keep].to_numpy(np.float32), Xte[keep].to_numpy(np.float32), len(keep)


def fit_predict(name, mk, Xtr, ytr, Xte, classes):
    enc = {c: i for i, c in enumerate(classes)}
    yi = np.array([enc[c] for c in ytr])
    w = compute_sample_weight("balanced", yi)
    m = mk()
    Xtr_ = Xtr if name in ("XGB", "LGBM", "CAT") else np.nan_to_num(Xtr, nan=-1.0)
    Xte_ = Xte if name in ("XGB", "LGBM", "CAT") else np.nan_to_num(Xte, nan=-1.0)
    t0 = time.perf_counter()
    m.fit(Xtr_, yi, sample_weight=w)
    fit_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    pi = np.asarray(m.predict(Xte_)).ravel().astype(int)
    pred_ms = (time.perf_counter() - t0) / max(len(Xte_), 1) * 1000
    return np.array(classes)[pi], fit_s, pred_ms


def hybrid_pt(Xtr, ytr, Xte, n_est, benign="benign"):
    """Stage-1 DT (benign/saldiri, balanced) -> Stage-2 XGB (saldiri turu, balanced sample_weight)."""
    t0 = time.perf_counter()
    ybin = (ytr != benign).astype(int)
    dt = DecisionTreeClassifier(max_depth=30, class_weight="balanced", random_state=SEED)
    dt.fit(np.nan_to_num(Xtr, nan=-1.0), ybin)
    att = ytr != benign
    acls = sorted(set(ytr[att]))
    enc = {c: i for i, c in enumerate(acls)}
    ya = np.array([enc[c] for c in ytr[att]])
    xgb = XGBClassifier(n_estimators=n_est, max_depth=12, learning_rate=0.1, tree_method="hist", n_jobs=NJ,
                        random_state=SEED, verbosity=0)
    xgb.fit(Xtr[att], ya, sample_weight=compute_sample_weight("balanced", ya))
    fit_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    s1 = dt.predict(np.nan_to_num(Xte, nan=-1.0))
    pred = np.full(len(Xte), benign, dtype=object)
    m = s1 == 1
    if m.any():
        pred[m] = np.array(acls)[np.asarray(xgb.predict(Xte[m])).astype(int)]
    pred_ms = (time.perf_counter() - t0) / max(len(Xte), 1) * 1000
    return pred.astype(str), fit_s, pred_ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--tasks", default="host,power,net")
    args = ap.parse_args()
    n_est = 20 if args.smoke else 300
    folds = [0] if args.smoke else list(range(5))
    mdl = models(n_est)
    if args.smoke:
        mdl = {k: mdl[k] for k in ("DT", "XGB")}
    out_csv = OUT / ("metrics_smoke.csv" if args.smoke else "metrics.csv")
    pc_path = OUT / ("per_class_smoke.jsonl" if args.smoke else "per_class.jsonl")
    if out_csv.exists():
        out_csv.unlink()
    if pc_path.exists():
        pc_path.unlink()
    info = {"script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "smoke": args.smoke,
            "started": datetime.now().isoformat(timespec="seconds"), "n_est": n_est, "purge": PURGE, "seed": SEED}
    rows = []
    for task in args.tasks.split(","):
        s, X = load(task)
        classes = sorted(s["label"].unique())
        y = s["label"].to_numpy()
        log.info("GOREV %s: n=%d, ozellik=%d, sinif=%d", task, len(s), X.shape[1], len(classes))
        runs = [(m, f) for m, f in mdl.items()]
        if task in ("host", "power"):
            runs.append(("HybridPT", None))
        for protocol in ("random", "main"):
            for k in folds:
                tr, te = fold_masks(s, protocol, k)
                Xtr, Xte, nf = prep(X[tr], X[te])
                for name, mk in runs:
                    if name == "HybridPT":
                        p, fit_s, pred_ms = hybrid_pt(Xtr, y[tr], Xte, n_est)
                    else:
                        p, fit_s, pred_ms = fit_predict(name, mk, Xtr, y[tr], Xte, classes)
                    met, pc = metrics(y[te], p, classes)
                    r = {"task": task, "protocol": protocol, "fold": k, "model": name, "n_train": int(tr.sum()),
                         "n_test": int(te.sum()), "n_feat": nf, "fit_s": round(fit_s, 2),
                         "pred_ms_per_win_batch": round(pred_ms, 4), **{a: round(b, 4) for a, b in met.items()}}
                    rows.append(r)
                    pd.DataFrame([r]).reindex(columns=COLS).to_csv(out_csv, mode="a", header=not out_csv.exists(),
                                                                   index=False)
                    with open(pc_path, "a", encoding="utf-8") as fh:
                        fh.write(json.dumps({**{kk: r[kk] for kk in ("task", "protocol", "fold", "model")},
                                             "per_class_f1": pc,
                                             "confusion": confusion_matrix(y[te], p, labels=classes).tolist(),
                                             "labels": classes}) + "\n")
                    if not args.smoke:
                        pd.DataFrame({"session": s["session"].values[te], "win_idx": s["win_idx"].values[te],
                                      "y": y[te], "p": p}).to_parquet(
                            OUT / "preds" / f"{task}_{protocol}_{name}_f{k}.parquet", index=False)
                    log.info("%s %s f%d %-8s macroF1=%.4f acc=%.4f fit=%.1fs", task, protocol, k, name,
                             met["macro_f1"], met["accuracy"], fit_s)
                # sizinti denetimleri: yalnizca konum / zaman
                for leak_col in (["win_idx", "t_rel"] if task == "host" else ["win_idx"]):
                    Ltr = s.loc[tr, [leak_col]].to_numpy(float)
                    Lte = s.loc[te, [leak_col]].to_numpy(float)
                    dt = DecisionTreeClassifier(max_depth=30, random_state=SEED).fit(
                        Ltr, y[tr], sample_weight=compute_sample_weight("balanced", y[tr]))
                    met, _ = metrics(y[te], dt.predict(Lte), classes)
                    r = {"task": task, "protocol": protocol, "fold": k, "model": f"LEAK_{leak_col}",
                         "n_train": int(tr.sum()), "n_test": int(te.sum()), "n_feat": 1,
                         **{a: round(b, 4) for a, b in met.items()}}
                    rows.append(r)
                    pd.DataFrame([r]).reindex(columns=COLS).to_csv(out_csv, mode="a", header=False, index=False)
                    log.info("%s %s f%d LEAK_%s macroF1=%.4f", task, protocol, k, leak_col, met["macro_f1"])
    info["finished"] = datetime.now().isoformat(timespec="seconds")
    (OUT / ("run_info_smoke.json" if args.smoke else "run_info.json")).write_text(json.dumps(info, indent=2),
                                                                                  encoding="utf-8")
    log.info("BITTI")


if __name__ == "__main__":
    main()
