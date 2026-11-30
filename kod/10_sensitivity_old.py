"""Duyarlilik: supheli CHARGING-ICMP-FRAGMENTATION_old oturumu egitim ve testten tamamen cikarilmis host gorevi.

E6'da bu oturumun host imzasi icmp-flood ile ayirt edilemedi (%97-98 icmp-flood tahmini). Burada E1-E3 agac
modelleri ve Hybrid-PT ayni protokollerle (P-main: oturum blok kat tanimi degismez; P-random: suzulmus kume uzerinde
yeniden tabakali 5 kat) yeniden kosulur. CatBoost sure nedeniyle dahil degil.
Cikti: results/sens_old/metrics.csv, per_class.jsonl, preds/
"""
import hashlib
import importlib.util
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "sens_old"
(OUT / "preds").mkdir(parents=True, exist_ok=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    handlers=[logging.FileHandler(ROOT / "logs" / "10_sensitivity_old.log", encoding="utf-8"),
                              logging.StreamHandler(sys.stdout)])
log = logging.getLogger("sens")
_spec = importlib.util.spec_from_file_location("tree04", Path(__file__).with_name("04_tree.py"))
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)
DROP = "EVSE-B-CHARGING-ICMP-FRAGMENTATION_old"
N_EST = 300


def main():
    s, X = T.load("host")
    keep = (s["session"] != DROP).to_numpy()
    s, X = s[keep].reset_index(drop=True), X[keep].reset_index(drop=True)
    f = np.empty(len(s), int)
    for k, (_, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=T.SEED).split(np.zeros(len(s)),
                                                                                           s["label"])):
        f[te] = k
    s["fold_random"] = f
    y = s["label"].to_numpy()
    classes = sorted(set(y))
    mdl = T.models(N_EST)
    mdl.pop("CAT")
    path, pcp = OUT / "metrics.csv", OUT / "per_class.jsonl"
    for p in (path, pcp):
        if p.exists():
            p.unlink()
    info = {"script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "dropped_session": DROP,
            "n": len(s), "started": datetime.now().isoformat(timespec="seconds")}
    for protocol in ("main", "random"):
        for k in range(5):
            tr, te = T.fold_masks(s, protocol, k)
            Xtr, Xte, nf = T.prep(X[tr], X[te])
            for name in list(mdl) + ["HybridPT"]:
                if name == "HybridPT":
                    p, fit_s, pred_ms = T.hybrid_pt(Xtr, y[tr], Xte, N_EST)
                else:
                    p, fit_s, pred_ms = T.fit_predict(name, mdl[name], Xtr, y[tr], Xte, classes)
                met, pc = T.metrics(y[te], p, classes)
                r = {"task": "host_no_old", "protocol": protocol, "fold": k, "model": name, "n_train": int(tr.sum()),
                     "n_test": int(te.sum()), "n_feat": nf, "fit_s": round(fit_s, 2),
                     "pred_ms_per_win_batch": round(pred_ms, 4), **{a: round(b, 4) for a, b in met.items()}}
                pd.DataFrame([r]).reindex(columns=T.COLS).to_csv(path, mode="a", header=not path.exists(), index=False)
                with open(pcp, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps({q: r[q] for q in ("protocol", "fold", "model")} | {"per_class_f1": pc}) + "\n")
                pd.DataFrame({"session": s["session"].values[te], "win_idx": s["win_idx"].values[te], "y": y[te],
                              "p": p}).to_parquet(OUT / "preds" / f"host_{protocol}_{name}_f{k}.parquet", index=False)
                log.info("%s f%d %-8s macroF1=%.4f", protocol, k, name, met["macro_f1"])
    info["finished"] = datetime.now().isoformat(timespec="seconds")
    (OUT / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    log.info("BITTI")


if __name__ == "__main__":
    main()
