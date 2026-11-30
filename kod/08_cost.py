"""E8: maliyet olcumu (x86, tek is parcacigi). PLAN v3 §4.

Modeller host gorevinin tamami (11.685 pencere, slowloris ve ayrilmis oturum haric) ile egitilir.
Olculenler: serilestirilmis model boyutu, tek pencere gecikmesi (isinma 50, 1000 tekrar, medyan/p99),
toplu cikarim (pencere basina). Hybrid-PT icin: yalnizca Stage-1 (benign yolu) ve Stage-1+Stage-2 (saldiri yolu).
ARM olcumu ayri (cihaz karari kullanicida).
Not: olcum temiz makinede yapilmalidir (GEC2026 10_clean_cost ile cakismamali).
Cikti: results/e8_cost/cost.csv, run_info.json
"""
import hashlib
import importlib.util
import io
import json
import logging
import os
import pickle
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "e8_cost"
OUT.mkdir(parents=True, exist_ok=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    handlers=[logging.FileHandler(ROOT / "logs" / "08_cost.log", encoding="utf-8"),
                              logging.StreamHandler(sys.stdout)])
log = logging.getLogger("E8")
_spec = importlib.util.spec_from_file_location("tree04", Path(__file__).with_name("04_tree.py"))
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)
from catboost import CatBoostClassifier  # noqa: E402
from lightgbm import LGBMClassifier  # noqa: E402
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier  # noqa: E402
from sklearn.tree import DecisionTreeClassifier  # noqa: E402
from sklearn.utils.class_weight import compute_sample_weight  # noqa: E402
from xgboost import XGBClassifier  # noqa: E402

SEED, N_EST, REPS, WARM = T.SEED, 300, 1000, 50


def size_bytes(m):
    return len(pickle.dumps(m, protocol=pickle.HIGHEST_PROTOCOL))


def single_thread(m):
    if isinstance(m, (RandomForestClassifier, ExtraTreesClassifier)):
        m.set_params(n_jobs=1)
    elif isinstance(m, XGBClassifier):
        m.set_params(n_jobs=1)
    elif isinstance(m, LGBMClassifier):
        m.set_params(n_jobs=1)
    return m


def predict_fn(m):
    """Tek is parcacikli tahmin fonksiyonu (CatBoost egitilmis modelde parametre degisimine izin vermez)."""
    if isinstance(m, CatBoostClassifier):
        return lambda x: m.predict(x, thread_count=1)
    return m.predict


def lat(fn, X, rng):
    idx = rng.integers(0, len(X), WARM + REPS)
    ts = []
    for j, i in enumerate(idx):
        x = X[i:i + 1]
        t0 = time.perf_counter_ns()
        fn(x)
        dt = time.perf_counter_ns() - t0
        if j >= WARM:
            ts.append(dt / 1e6)
    t0 = time.perf_counter()
    fn(X)
    batch = (time.perf_counter() - t0) / len(X) * 1000
    return float(np.median(ts)), float(np.percentile(ts, 99)), batch


def main():
    s, X = T.load("host")
    X = X.loc[:, X.nunique() > 1].fillna(0)
    Xn = X.to_numpy(np.float32)
    y = s["label"].to_numpy()
    cls = np.array(sorted(set(y)))
    yi = np.searchsorted(cls, y)
    w = compute_sample_weight("balanced", yi)
    rng = np.random.default_rng(SEED)
    makers = {
        "DT": lambda: DecisionTreeClassifier(max_depth=30, random_state=SEED),
        "RF": lambda: RandomForestClassifier(n_estimators=N_EST, n_jobs=T.NJ, random_state=SEED),
        "ET": lambda: ExtraTreesClassifier(n_estimators=N_EST, n_jobs=T.NJ, random_state=SEED),
        "XGB": lambda: XGBClassifier(n_estimators=N_EST, max_depth=12, learning_rate=0.1, tree_method="hist",
                                     n_jobs=T.NJ, random_state=SEED, verbosity=0),
        "LGBM": lambda: LGBMClassifier(n_estimators=N_EST, learning_rate=0.1, n_jobs=T.NJ, random_state=SEED,
                                       verbose=-1),
        "CAT": lambda: CatBoostClassifier(iterations=N_EST, depth=8, learning_rate=0.1, thread_count=T.NJ,
                                          random_seed=SEED, verbose=False),
    }
    rows = []
    for name, mk in makers.items():
        t0 = time.perf_counter()
        m = mk().fit(Xn, yi, sample_weight=w)
        fit_s = time.perf_counter() - t0
        single_thread(m)
        med, p99, batch = lat(predict_fn(m), Xn, rng)
        rows.append({"model": name, "n_feat": Xn.shape[1], "size_kb": round(size_bytes(m) / 1024, 1),
                     "fit_s": round(fit_s, 1), "lat_median_ms": round(med, 3), "lat_p99_ms": round(p99, 3),
                     "batch_ms_per_win": round(batch, 4)})
        log.info("%s", rows[-1])
        pd.DataFrame(rows).to_csv(OUT / "cost.csv", index=False, encoding="utf-8")   # ara kayit
    # Hybrid-PT
    b = (y != "benign").astype(int)
    dt = DecisionTreeClassifier(max_depth=30, class_weight="balanced", random_state=SEED).fit(Xn, b)
    a = y != "benign"
    acls = np.array(sorted(set(y[a])))
    ya = np.searchsorted(acls, y[a])
    xgb = XGBClassifier(n_estimators=N_EST, max_depth=12, learning_rate=0.1, tree_method="hist", n_jobs=1,
                        random_state=SEED, verbosity=0).fit(Xn[a], ya, sample_weight=compute_sample_weight("balanced", ya))
    med1, p991, _ = lat(dt.predict, Xn[~a], rng)

    def both(x):
        if dt.predict(x)[0] == 1:
            xgb.predict(x)
    med2, p992, _ = lat(both, Xn[a], rng)
    frac_att = float(a.mean())
    rows.append({"model": "HybridPT", "n_feat": Xn.shape[1], "size_kb": round((size_bytes(dt) + size_bytes(xgb)) / 1024, 1),
                 "lat_median_ms": round((1 - frac_att) * med1 + frac_att * med2, 3),
                 "lat_p99_ms": round(max(p991, p992), 3),
                 "stage1_only_median_ms": round(med1, 3), "stage1_2_median_ms": round(med2, 3),
                 "note": f"agirlikli medyan; saldiri orani {frac_att:.3f}"})
    log.info("%s", rows[-1])
    pd.DataFrame(rows).to_csv(OUT / "cost.csv", index=False, encoding="utf-8")
    info = {"script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "cpu": platform.processor(), "machine": platform.machine(), "python": platform.python_version(),
            "n_cpu": os.cpu_count(), "reps": REPS, "warmup": WARM, "finished": datetime.now().isoformat(timespec="seconds")}
    (OUT / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    log.info("BITTI")


if __name__ == "__main__":
    main()
