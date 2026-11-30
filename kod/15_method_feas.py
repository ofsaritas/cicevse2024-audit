"""M1: kayma-dayanikli tespit icin yontem fizibilitesi (host gorevi, 16 sinif). Kapili deney: once tek tohum.

Hedef zayiflik: kronolojik ekstrapolasyon (R2 jtemp: 0,867 -> 0,763) ve durumlar arasi aktarim (E4: 0,21-0,40).
Yontemler (hepsi LGBM, E1 hiperparametreleri, dengeli sample_weight):
  base  LGBM.
  DAFS  Drift-Adversarial Feature Screening. YALNIZCA egitim kumesinde: her oturumun egitim pencereleri sirayla
        erken/gec diye ikiye ayrilir; ozelliklerden erken/gec ayirt eden bir ikili LGBM, (oturum, ~1 dk) kume
        gruplu 3 katla OOF AUC verir. AUC < AUC_STOP olana dek en onemli (gain) STEP ozellik atilir; sinif
        ayiriciligi en yuksek PROTECT orani (ANOVA F) korunur. Sonra base ayni ozellik alt kumesinde egitilir.
  JTT   Just-Train-Twice'in zamansal uyarlamasi: egitim kumesinde oturum ici 3 zaman blogu ile OOF tahmin;
        yanlis siniflanan pencerelerin agirligi LAMBDA ile carpilip yeniden egitilir.
Degerlendirme: chrono (R2 jtemp maskeleri), P-main (5 blok kat, 1 pencere purge; 04_tree.fold_masks),
               idle2charging ve charging2idle aktarimi (ortak siniflar).
Kapi (onceden belirlendi): chrono veya aktarimda Delta(yontem - base) > 0 ve %95 GA 0'i icermiyor; P-main'de
               anlamli kayip yok (GA ust siniri >= 0).
Cikti: results/m1/metrics.csv, pairs.csv, gate.json, dafs_features.csv, preds/*.parquet, run_info.json
Kullanim: python -I -X utf8 kod/15_method_feas.py [--smoke] [--seeds 42 ...]
"""
import argparse
import hashlib
import importlib.util
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.feature_selection import f_classif
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.utils.class_weight import compute_sample_weight

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "m1"
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    handlers=[logging.FileHandler(ROOT / "logs" / "15_method_feas.log", encoding="utf-8"),
                              logging.StreamHandler(sys.stdout)])
log = logging.getLogger("m1")


def _imp(name, fname):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(fname))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


T = _imp("tree04", "04_tree.py")
R = _imp("repro13", "13_repro_lit.py")
S = _imp("stats11", "11_stats.py")
NJ, K = T.NJ, 5
AUC_STOP, STEP, PROTECT, MAX_DROP = 0.60, 10, 0.05, 0.5
LAMBDA = 4.0
COLS = ["eval", "method", "seed", "fold", "n_train", "n_test", "n_feat", "fit_s", "accuracy", "macro_f1",
        "adv_auc_start", "adv_auc_end"]


def emit(row):
    path = OUT / "metrics.csv"
    pd.DataFrame([row]).reindex(columns=COLS).to_csv(path, mode="a", header=not path.exists(), index=False)
    log.info("%s %s s%s f%s n_feat=%s macroF1=%.4f", row["eval"], row["method"], row["seed"], row["fold"],
             row["n_feat"], row["macro_f1"])


def lgbm(n_est, seed, **kw):
    return LGBMClassifier(n_estimators=n_est, learning_rate=0.1, n_jobs=NJ, random_state=seed, verbose=-1, **kw)


def fit(X, y, w, n_est, seed):
    return lgbm(n_est, seed).fit(X, y, sample_weight=w)


def adv_auc(X, a, groups, seed):
    oof = np.zeros(len(a))
    for tr, te in GroupKFold(3).split(X, a, groups):
        m = lgbm(100, seed).fit(X[tr], a[tr])
        oof[te] = m.predict_proba(X[te])[:, 1]
    return roc_auc_score(a, oof), m


def dafs(X, y, sess, win, seed):
    """Egitim kumesinde zamansal kaymayi tasiyan ozellikleri eler; tutulan sutun indekslerini dondurur."""
    q = pd.Series(win).groupby(sess).rank(method="first", pct=True).to_numpy()
    a = (q > 0.5).astype(int)
    groups = pd.Series(sess).str.cat((win // 12).astype(str), sep="|").to_numpy()
    F, _ = f_classif(X, y)
    F = np.nan_to_num(F)
    protect = set(np.argsort(-F)[: max(1, int(PROTECT * X.shape[1]))])
    keep = list(range(X.shape[1]))
    auc0, m = adv_auc(X, a, groups, seed)
    auc = auc0
    while auc >= AUC_STOP and len(keep) > (1 - MAX_DROP) * X.shape[1]:
        imp = m.booster_.feature_importance("gain")
        order = [keep[i] for i in np.argsort(-imp) if keep[i] not in protect]
        drop = set(order[:STEP])
        if not drop:
            break
        keep = [c for c in keep if c not in drop]
        auc, m = adv_auc(X[:, keep], a, groups, seed)
    return np.array(keep), auc0, auc


def jtt_weights(X, y, sess, win, n_est, seed):
    w = compute_sample_weight("balanced", y)
    fold = R.blocks(win, sess, k=3)
    oof = np.empty(len(y), int)
    for k in range(3):
        te = fold == k
        oof[te] = fit(X[~te], y[~te], w[~te], n_est, seed).predict(X[te]).astype(int).ravel()
    return w * np.where(oof != y, LAMBDA, 1.0)


def run(method, X, y, s, tr, te, n_est, seed):
    sess, win = s["session"].to_numpy(), s["win_idx"].to_numpy()
    t0 = time.time()
    a0 = a1 = np.nan
    cols = np.arange(X.shape[1])
    if method == "DAFS":
        cols, a0, a1 = dafs(X[tr], y[tr], sess[tr], win[tr], seed)
    Xtr, Xte = X[tr][:, cols], X[te][:, cols]
    if method == "JTT":
        w = jtt_weights(Xtr, y[tr], sess[tr], win[tr], n_est, seed)
    else:
        w = compute_sample_weight("balanced", y[tr])
    p = fit(Xtr, y[tr], w, n_est, seed).predict(Xte).astype(int).ravel()
    return p, len(cols), time.time() - t0, a0, a1, cols


def chrono_masks(s):
    """13_repro_lit.r2 jtemp ile birebir: ilk %60 egitim, son %20 test, test sinirindan 1 pencere purge."""
    pos = s.groupby("session")["win_idx"].rank(method="first").to_numpy() - 1
    q = pos / s.groupby("session")["win_idx"].transform("size").to_numpy()
    tr, te = q < 0.6, q >= 0.8
    first_te = s.assign(q=q)[te].groupby("session")["win_idx"].min()
    near = (s["win_idx"] >= s["session"].map(first_te) - 1).to_numpy() & ~te
    return tr & ~near, te


def evals(s, smoke):
    out = {"chrono": [(0, *chrono_masks(s))]}
    ks = [0] if smoke else range(K)
    out["pmain"] = [(k, *T.fold_masks(s, "main", k)) for k in ks]
    st, lab = s["state"].to_numpy(), s["label"].to_numpy()
    common = sorted(set(lab[st == "idle"]) & set(lab[st == "charging"]))
    for src, dst in (("idle", "charging"), ("charging", "idle")):
        out[f"{src}2{dst}"] = [(0, (st == src) & np.isin(lab, common), (st == dst) & np.isin(lab, common))]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    ap.add_argument("--methods", nargs="+", default=["base", "DAFS", "JTT"])
    a = ap.parse_args()
    global OUT
    if a.smoke:
        OUT = OUT.with_name("m1_smoke")
    (OUT / "preds").mkdir(parents=True, exist_ok=True)
    for f in [OUT / "metrics.csv", *(OUT / "preds").glob("*.parquet")]:
        f.unlink(missing_ok=True)
    n_est = 20 if a.smoke else 300
    info = {"started": datetime.now().isoformat(timespec="seconds"), "args": vars(a), "n_est": n_est,
            "auc_stop": AUC_STOP, "step": STEP, "protect": PROTECT, "max_drop": MAX_DROP, "lambda": LAMBDA,
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    s, Xdf = T.load("host")
    if a.smoke:
        s = s.groupby("session", group_keys=False).apply(lambda g: g.iloc[: max(10, len(g) // 4)])
        Xdf = Xdf.loc[s.index]
        s, Xdf = s.reset_index(drop=True), Xdf.reset_index(drop=True)
    Xdf = Xdf[Xdf.columns[Xdf.nunique() > 1]].fillna(0)
    X = Xdf.to_numpy(np.float32)
    labels = np.array(sorted(s["label"].unique()))
    y = np.searchsorted(labels, s["label"].to_numpy())
    feat_log = []
    for ev, splits in evals(s, a.smoke).items():
        for seed in a.seeds:
            for method in a.methods:
                P = np.full(len(y), -1)
                for k, tr, te in splits:
                    p, nf, fs, a0, a1, cols = run(method, X, y, s, tr, te, n_est, seed)
                    P[te] = p
                    emit({"eval": ev, "method": method, "seed": seed, "fold": k, "n_train": int(tr.sum()),
                          "n_test": int(te.sum()), "n_feat": nf, "fit_s": round(fs, 1),
                          "accuracy": round(float((p == y[te]).mean()), 4),
                          "macro_f1": round(float(f1_score(y[te], p, average="macro")), 4),
                          "adv_auc_start": round(a0, 4) if a0 == a0 else np.nan,
                          "adv_auc_end": round(a1, 4) if a1 == a1 else np.nan})
                    if method == "DAFS":
                        dropped = sorted(set(Xdf.columns) - set(Xdf.columns[cols]))
                        feat_log.append({"eval": ev, "seed": seed, "fold": k, "n_dropped": len(dropped),
                                         "dropped": ";".join(dropped)})
                m = P >= 0
                pd.DataFrame({"session": s["session"][m].to_numpy(), "win_idx": s["win_idx"][m].to_numpy(),
                              "y": labels[y[m]], "p": labels[P[m]]}).to_parquet(
                    OUT / "preds" / f"{ev}_{method}_s{seed}.parquet", index=False)
    pd.DataFrame(feat_log).to_csv(OUT / "dafs_features.csv", index=False)

    rng = np.random.default_rng(42)
    rows, gate = [], {}
    for ev in evals(s, a.smoke):
        for seed in a.seeds:
            base = pd.read_parquet(OUT / "preds" / f"{ev}_base_s{seed}.parquet")
            point_b = S.ci_single(base, list(labels), rng)
            rows.append({"eval": ev, "seed": seed, "a": "base", "b": "-", "macro_f1": round(point_b[0], 4),
                         "lo": round(point_b[1], 4), "hi": round(point_b[2], 4)})
            for method in [m for m in a.methods if m != "base"]:
                d = pd.read_parquet(OUT / "preds" / f"{ev}_{method}_s{seed}.parquet")
                r = S.pair(d, base, list(labels), rng)
                rows.append({"eval": ev, "seed": seed, "a": method, "b": "base", "macro_f1": np.nan, **r})
    pr = pd.DataFrame(rows)
    pr.to_csv(OUT / "pairs.csv", index=False)
    for method in [m for m in a.methods if m != "base"]:
        d = pr[(pr["a"] == method)]
        gain = d[d["eval"] != "pmain"]
        pm = d[d["eval"] == "pmain"]
        passed = bool(((gain["delta"] > 0) & (gain["lo"] > 0)).any() and (pm["hi"] >= 0).all())
        gate[method] = {"passed": passed, "deltas": d[["eval", "seed", "delta", "lo", "hi"]].to_dict("records")}
        log.info("KAPI %s: %s", method, "GECTI" if passed else "GECMEDI")
    (OUT / "gate.json").write_text(json.dumps(gate, indent=2), encoding="utf-8")
    info["finished"] = datetime.now().isoformat(timespec="seconds")
    (OUT / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
