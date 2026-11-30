"""Hakem duyarlilik analizleri (2026-11-18), CPU.

S1 purge   : host gorevi, P-main purge = 1, 3, 6, 12 pencere (~5, 15, 30, 60 s); LightGBM ve XGBoost.
             Havuzlanmis macro-F1, kume-bootstrap GA ve purge=1'e gore eslestirilmis fark; ayrica P-random'a gore sisirme.
S2 kume    : mevcut E1 tahminleri (results/e1_e3/preds) uzerinde bootstrap kume uzunlugu 12, 36, 60, 120 pencere
             (~1, 3, 5, 10 dk) ve test blogu (oturum x kat); GA ve sisirme GA'si.
S3 guc kaymasi: guc orneklerinin yeniden kurulan zamanlari delta = -2, -1, 0, +1, +2 s kaydirilip host pencerelerine
             yeniden toplulastirilir; E5 guc yan kanali (has_pwr=1 pencereleri, P-main) LightGBM ile yeniden kosulur.
Hiperparametreler ve ornek agirliklari 04_tree.py / 05_e4_e5.py ile ayni. Cikti: results/sens_eval/*.csv, run_info.json
Kullanim: python -I -X utf8 kod/19_sensitivity.py [--nj 4]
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
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
H = ROOT / "results" / "hazirlik"
OUT = ROOT / "results" / "sens_eval"
OUT.mkdir(parents=True, exist_ok=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    handlers=[logging.FileHandler(ROOT / "logs" / "19_sensitivity.log", encoding="utf-8"),
                              logging.StreamHandler(sys.stdout)])
log = logging.getLogger("sens")

SEED = 42
N_EST = 300
PURGES = [1, 3, 6, 12]
CLUSTERS = [12, 36, 60, 120, "block"]
SHIFTS = [-2, -1, 0, 1, 2]
PWR_FEATS = ["shunt_voltage", "bus_voltage_V", "current_mA", "power_mW"]


def module(name, fn):
    sp = importlib.util.spec_from_file_location(name, ROOT / "kod" / fn)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


T = module("tree04", "04_tree.py")
S = module("stats11", "11_stats.py")


def model(fam, nj):
    if fam == "LGBM":
        return LGBMClassifier(n_estimators=N_EST, learning_rate=0.1, n_jobs=nj, random_state=SEED, verbose=-1)
    return XGBClassifier(n_estimators=N_EST, max_depth=12, learning_rate=0.1, tree_method="hist", n_jobs=nj,
                         random_state=SEED, verbosity=0)


def fit_pred(fam, nj, Xtr, ytr, Xte, classes):
    keep = Xtr.columns[Xtr.nunique(dropna=False) > 1]
    enc = {c: i for i, c in enumerate(classes)}
    yi = np.array([enc[c] for c in ytr])
    m = model(fam, nj)
    m.fit(Xtr[keep].to_numpy(np.float32), yi, sample_weight=compute_sample_weight("balanced", yi))
    return np.array(classes)[np.asarray(m.predict(Xte[keep].to_numpy(np.float32))).ravel().astype(int)]


def masks(s, k, purge):
    te = (s["fold_main"] == k).values
    lo = s[te].groupby("session")["win_idx"].min()
    hi = s[te].groupby("session")["win_idx"].max()
    l, h = s["session"].map(lo), s["session"].map(hi)
    near = l.notna() & (s["win_idx"] >= l - purge) & (s["win_idx"] <= h + purge)
    return ~te & ~near.values, te


def cluster_ids(d, w, fold=None):
    if w == "block":
        return d["session"].astype(str) + "|" + d["fold"].astype(str)
    return d["session"].astype(str) + "|" + (d["win_idx"] // w).astype(str)


def boot(dA, dB, labels, w, rng):
    """dA tek basina GA; dB verilirse (dA - dB) eslestirilmis fark GA'si (ayni pencereler)."""
    if dB is not None:
        dA = dA.merge(dB[["session", "win_idx", "p"]].rename(columns={"p": "pB"}), on=["session", "win_idx"])
    dA = dA.copy()
    dA["cl"] = cluster_ids(dA, w)
    cl = pd.Index(sorted(dA["cl"].unique()))
    tp, fp, fn = S.counts(dA, labels, cl)
    W = S.boot_w(len(cl), rng)
    a = S.macro(W @ tp, W @ fp, W @ fn)
    pt = float(S.macro(tp.sum(0), fp.sum(0), fn.sum(0)))
    if dB is not None:
        tpb, fpb, fnb = S.counts(dA.assign(p=dA["pB"]), labels, cl)
        a = a - S.macro(W @ tpb, W @ fpb, W @ fnb)
        pt -= float(S.macro(tpb.sum(0), fpb.sum(0), fnb.sum(0)))
    lo, hi = np.percentile(a, [2.5, 97.5])
    return round(pt, 4), round(float(lo), 4), round(float(hi), 4), len(cl)


def s1_purge(nj, rng):
    s, X = T.load("host")
    y = s["label"].to_numpy()
    labels = sorted(set(y))
    rows, preds = [], {}
    for fam in ("LGBM", "XGB"):
        rnd = pd.concat([pd.read_parquet(f) for f in sorted((ROOT / "results" / "e1_e3" / "preds")
                                                            .glob(f"host_random_{fam}_f*.parquet"))])
        for pg in PURGES:
            parts, ntr = [], []
            for k in range(5):
                tr, te = masks(s, k, pg)
                p = fit_pred(fam, nj, X[tr], y[tr], X[te], labels)
                parts.append(pd.DataFrame({"session": s.loc[te, "session"].values, "win_idx": s.loc[te, "win_idx"]
                                           .values, "fold": k, "y": y[te], "p": p}))
                ntr.append(int(tr.sum()))
                log.info("S1 %s purge=%d fold=%d n_train=%d", fam, pg, k, tr.sum())
            d = pd.concat(parts, ignore_index=True)
            d.to_parquet(OUT / f"s1_{fam}_purge{pg}.parquet", index=False)
            preds[(fam, pg)] = d
            mf, lo, hi, _ = boot(d, None, labels, 12, rng)
            r = {"model": fam, "purge_win": pg, "purge_s": pg * 5, "n_train_mean": int(np.mean(ntr)),
                 "macro_f1": mf, "lo": lo, "hi": hi}
            if pg != 1:
                r["d_vs_purge1"], r["d_lo"], r["d_hi"], _ = boot(d, preds[(fam, 1)], labels, 12, rng)
            r["infl"], r["infl_lo"], r["infl_hi"], _ = boot(rnd.assign(fold=-1), d, labels, 12, rng)
            rows.append(r)
            log.info("S1 %s", r)
    pd.DataFrame(rows).to_csv(OUT / "s1_purge.csv", index=False, encoding="utf-8")


def s2_cluster(rng):
    s = pd.read_parquet(H / "split_host.parquet")[["session", "win_idx", "fold_main"]].rename(columns={"fold_main": "fold"})
    rows = []
    for fam in ("LGBM", "XGB", "HybridPT"):
        P = {pr: pd.concat([pd.read_parquet(f) for f in sorted((ROOT / "results" / "e1_e3" / "preds")
                                                               .glob(f"host_{pr}_{fam}_f*.parquet"))]).merge(
            s, on=["session", "win_idx"]) for pr in ("main", "random")}
        labels = sorted(set(P["main"]["y"]))
        for w in CLUSTERS:
            mf, lo, hi, ncl = boot(P["main"], None, labels, w, rng)
            inf, ilo, ihi, _ = boot(P["random"], P["main"], labels, w, rng)
            rows.append({"model": fam, "cluster": w, "n_clusters": ncl, "macro_f1": mf, "lo": lo, "hi": hi,
                         "infl": inf, "infl_lo": ilo, "infl_hi": ihi})
            log.info("S2 %s", rows[-1])
    pd.DataFrame(rows).to_csv(OUT / "s2_cluster.csv", index=False, encoding="utf-8")


def s3_power_shift(nj, rng):
    sh = pd.read_parquet(H / "split_host.parquet")          # t_start / t_end zaten split tablosunda
    al = pd.read_csv(H / "alignment_table.csv")
    pmap = {r.host_session: r.pwr_session for r in al.itertuples() if str(r.pwr_session).startswith("PWR-")}
    ps = pd.read_parquet(H / "power_samples.parquet")
    s1 = sh[sh["has_pwr"] == 1].reset_index(drop=True)
    y = s1["label"].to_numpy()
    labels = sorted(set(y))
    rows, base = [], None
    for dlt in SHIFTS:
        feats = []
        for hs, g in s1.groupby("session"):
            smp = ps[ps["session"] == pmap[hs]].copy()
            smp["t"] = smp["t"] + pd.Timedelta(seconds=dlt)
            # pencereler birkac ms ust uste binebiliyor: ornek, baslangici kendinden once gelen son pencereye atanir
            g = g.sort_values("t_start")
            ts, te_ = g["t_start"].values, g["t_end"].values
            pos = np.searchsorted(ts, smp["t"].values, side="right") - 1
            ok = (pos >= 0) & (smp["t"].values < te_[np.clip(pos, 0, None)])
            smp = smp[ok].assign(row=g.index.values[pos[ok]])
            a = smp.groupby("row")[PWR_FEATS].agg(["mean", "std", "min", "max"])
            a.columns = [f"pwr_{st}_{c}" for c, st in a.columns]
            feats.append(a)
        P = pd.concat(feats).reindex(s1.index)
        parts = []
        for k in range(5):
            tr, te = masks(s1, k, 1)
            p = fit_pred("LGBM", nj, P[tr], y[tr], P[te], labels)
            parts.append(pd.DataFrame({"session": s1.loc[te, "session"].values, "win_idx": s1.loc[te, "win_idx"].values,
                                       "fold": k, "y": y[te], "p": p}))
        d = pd.concat(parts, ignore_index=True)
        mf, lo, hi, _ = boot(d, None, labels, 12, rng)
        r = {"shift_s": dlt, "covered_windows": int(P.notna().any(axis=1).sum()), "macro_f1": mf, "lo": lo, "hi": hi}
        if dlt == 0:
            base = d
        rows.append((r, d))
        log.info("S3 %s", r)
    out = []
    for r, d in rows:
        if r["shift_s"] != 0:
            r["d_vs_0"], r["d_lo"], r["d_hi"], _ = boot(d, base, labels, 12, rng)
        out.append(r)
    pd.DataFrame(out).to_csv(OUT / "s3_power_shift.csv", index=False, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nj", type=int, default=4)
    ap.add_argument("--only", default="s2,s3,s1")
    a = ap.parse_args()
    info = {"started": datetime.now().isoformat(timespec="seconds"), "nj": a.nj, "B": S.B, "seed": SEED,
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    rng = np.random.default_rng(SEED)
    t0 = time.time()
    for part in a.only.split(","):
        {"s1": lambda: s1_purge(a.nj, rng), "s2": lambda: s2_cluster(rng), "s3": lambda: s3_power_shift(a.nj, rng)}[part]()
    info["finished"] = datetime.now().isoformat(timespec="seconds")
    info["elapsed_s"] = round(time.time() - t0, 1)
    (OUT / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    log.info("done %s", info)


if __name__ == "__main__":
    main()
