"""E4 (K1, durum duyarlilik) ve E5 (K2, kaynak fuzyonu), CPU. PLAN v2 §3, §7, §8.

E4 — host gorevi (16 sinif), P-main 5 kat; iki model ailesi: HybridPT (DT->XGB) ve LGBM (tek asama).
  a  : State'ten habersiz
  b  : State ozellik olarak (gercek State)
  c  : State basina ayri model, gercek State ile yonlendirme
  d  : State basina ayri model, host ozelliklerinden TAHMIN edilen State ile yonlendirme (gercekci)
  e  : State-ozgu benign temel cizgisine gore olcekleme (egitim katindaki o State'in benign medyan/IQR'i)
  Aktarim: idle'da egit -> charging'de test (ve tersi), ortak siniflar; a ve e. e icin hedef State'in
  benign oturumunun ilk %20'si kalibrasyon olarak ayrilir ve her iki varyantta testten cikarilir.
E5 — alt kumelerde kaynak katkisi (P-main kat tanimlari korunur):
  host+guc : has_pwr=1 pencereleri (benign/cryptojacking/backdoor), host / guc / host+guc
  host+ag  : has_net=1 pencereleri (ag saldiri turu), host / ag / host+ag
  Eksiklik sizintisi denetimi: yalnizca has_pwr/has_net bayraklariyla host gorevinde model.
Cikti: results/e4_e5/metrics.csv, per_class.jsonl, run_info.json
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
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
H = ROOT / "results" / "hazirlik"
OUT = ROOT / "results" / "e4_e5"
OUT.mkdir(parents=True, exist_ok=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    handlers=[logging.FileHandler(ROOT / "logs" / "05_e4_e5.log", encoding="utf-8"),
                              logging.StreamHandler(sys.stdout)])
log = logging.getLogger("e4e5")
_spec = importlib.util.spec_from_file_location("tree04", Path(__file__).with_name("04_tree.py"))
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)          # load(), fold_masks(), metrics() ortak
SEED, NJ = T.SEED, T.NJ
CAL_FRAC = 0.2


class Fam:
    """Model ailesi: fit(X, y) -> predict(X)."""

    def __init__(self, name, n_est):
        self.name, self.n_est = name, n_est

    def fit(self, X, y):
        X = np.asarray(X, np.float32)
        if self.name == "LGBM":
            self.cls = np.array(sorted(set(y)))
            yi = np.searchsorted(self.cls, y)
            self.m = LGBMClassifier(n_estimators=self.n_est, learning_rate=0.1, n_jobs=NJ, random_state=SEED,
                                    verbose=-1).fit(X, yi, sample_weight=compute_sample_weight("balanced", yi))
            return self
        # HybridPT
        b = (y != "benign").astype(int)
        self.dt = DecisionTreeClassifier(max_depth=30, class_weight="balanced", random_state=SEED).fit(
            np.nan_to_num(X, nan=-1.0), b) if len(set(b)) > 1 else None
        self.only = None if len(set(b)) > 1 else ("benign" if b[0] == 0 else "attack")
        a = y != "benign"
        self.acls = np.array(sorted(set(y[a])))
        if len(self.acls) > 1:
            ya = np.searchsorted(self.acls, y[a])
            self.xgb = XGBClassifier(n_estimators=self.n_est, max_depth=12, learning_rate=0.1, tree_method="hist",
                                     n_jobs=NJ, random_state=SEED, verbosity=0).fit(
                X[a], ya, sample_weight=compute_sample_weight("balanced", ya))
        return self

    def predict(self, X):
        X = np.asarray(X, np.float32)
        if self.name == "LGBM":
            return self.cls[np.asarray(self.m.predict(X)).astype(int)]
        if self.dt is not None:
            att = self.dt.predict(np.nan_to_num(X, nan=-1.0)) == 1
        else:
            att = np.full(len(X), self.only == "attack")
        out = np.full(len(X), "benign", dtype=object)
        if att.any():
            out[att] = self.acls[np.asarray(self.xgb.predict(X[att])).astype(int)] if len(self.acls) > 1 \
                else self.acls[0]
        return out.astype(str)


def baseline_scale(Xtr_df, ytr, str_, Xapply_df, sapply):
    """Her State icin egitimdeki benign pencerelerin medyan/IQR'i ile olcekle."""
    Xa = Xapply_df.to_numpy(np.float64).copy()
    Xt = Xtr_df.to_numpy(np.float64)
    for st in np.unique(sapply):
        ref = Xt[(ytr == "benign") & (str_ == st)]
        if len(ref) < 10:
            raise ValueError(f"benign referans yetersiz: {st}")
        allnan = np.isnan(ref).all(0)                     # bu State'in benign'inde hic olculmemis olay
        r = np.where(allnan, 0.0, ref)
        med = np.where(allnan, 0.0, np.nanmedian(r, 0))
        iqr = np.nanpercentile(r, 75, 0) - np.nanpercentile(r, 25, 0)
        iqr = np.where(iqr > 0, iqr, np.where(np.abs(med) > 0, np.abs(med), 1.0))
        m = sapply == st
        Xa[m] = (Xa[m] - med) / iqr
    return Xa


def row(rec, y, p, labels):
    met, pc = T.metrics(y, p, labels)
    r = {**rec, **{k: round(v, 4) for k, v in met.items()}}
    return r, pc


def write(r, pc, labels, out_csv, pc_path):
    cols = ["exp", "variant", "model", "fold", "n_train", "n_test", "n_feat", "n_cal_benign", "state_pred_acc",
            "fit_s_all_variants", "macro_f1", "weighted_f1", "accuracy", "balanced_acc", "benign_fpr", "attack_fnr"]
    pd.DataFrame([r]).reindex(columns=cols).to_csv(out_csv, mode="a", header=not out_csv.exists(), index=False)
    with open(pc_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({k: r[k] for k in ("exp", "variant", "model", "fold")} | {"per_class_f1": pc,
                                                                                      "labels": labels}) + "\n")
    log.info("%s %-10s %-8s f%s macroF1=%.4f acc=%.4f", r["exp"], r["variant"], r["model"], r["fold"],
             r["macro_f1"], r["accuracy"])


SAVE_PREDS = True


def save_pred(r, sub, y, p):
    """Pencere bazinda tahmin kaydi (bootstrap GI ve McNemar icin; 11_stats.py)."""
    if not SAVE_PREDS:
        return
    d = OUT / "preds"
    d.mkdir(exist_ok=True)
    tag = f"{r['exp']}_{r['variant']}_{r['model']}_f{r['fold']}".replace("->", "_to_").replace("+", "plus")
    pd.DataFrame({"session": sub["session"].to_numpy(), "win_idx": sub["win_idx"].to_numpy(), "y": y,
                  "p": np.asarray(p).astype(str)}).to_parquet(d / f"{tag}.parquet", index=False)


def e4(s, X, n_est, folds, out_csv, pc_path):
    y = s["label"].to_numpy()
    st = s["state"].to_numpy()
    labels = sorted(set(y))
    for k in folds:
        tr, te = T.fold_masks(s, "main", k)
        keep = X.columns[X[tr].nunique(dropna=False) > 1]
        Xtr_df, Xte_df = X.loc[tr, keep], X.loc[te, keep]
        Xtr, Xte = Xtr_df.to_numpy(np.float32), Xte_df.to_numpy(np.float32)
        # d icin State tahmincisi (host ozelliklerinden)
        sp = LGBMClassifier(n_estimators=100, n_jobs=NJ, random_state=SEED, verbose=-1).fit(
            Xtr, (st[tr] == "charging").astype(int))
        st_hat = np.where(sp.predict(Xte) == 1, "charging", "idle")
        sacc = float((st_hat == st[te]).mean())
        Xtr_e = baseline_scale(Xtr_df, y[tr], st[tr], Xtr_df, st[tr])
        Xte_e = baseline_scale(Xtr_df, y[tr], st[tr], Xte_df, st[te])
        for fam in ("HybridPT", "LGBM"):
            t0 = time.perf_counter()
            preds = {}
            preds["a"] = Fam(fam, n_est).fit(Xtr, y[tr]).predict(Xte)
            sb_tr = (st[tr] == "charging").astype(np.float32)[:, None]
            sb_te = (st[te] == "charging").astype(np.float32)[:, None]
            preds["b"] = Fam(fam, n_est).fit(np.hstack([Xtr, sb_tr]), y[tr]).predict(np.hstack([Xte, sb_te]))
            per = {v: Fam(fam, n_est).fit(Xtr[st[tr] == v], y[tr][st[tr] == v]) for v in ("idle", "charging")}
            for var, route in (("c", st[te]), ("d", st_hat)):
                p = np.empty(te.sum(), dtype=object)
                for v in ("idle", "charging"):
                    m = route == v
                    if m.any():
                        p[m] = per[v].predict(Xte[m])
                preds[var] = p.astype(str)
            preds["e"] = Fam(fam, n_est).fit(Xtr_e, y[tr]).predict(Xte_e)
            for var, p in preds.items():
                r, pc = row({"exp": "E4", "variant": var, "model": fam, "fold": k, "n_train": int(tr.sum()),
                             "n_test": int(te.sum()), "state_pred_acc": round(sacc, 4) if var == "d" else None,
                             "fit_s_all_variants": round(time.perf_counter() - t0, 1)}, y[te], p, labels)
                write(r, pc, labels, out_csv, pc_path)
                save_pred(r, s[te], y[te], p)


def e4_transfer(s, X, n_est, out_csv, pc_path):
    y = s["label"].to_numpy()
    st = s["state"].to_numpy()
    common = sorted(set(y[st == "idle"]) & set(y[st == "charging"]))
    for src, dst in (("idle", "charging"), ("charging", "idle")):
        m_src = (st == src) & np.isin(y, common)
        m_dst = (st == dst) & np.isin(y, common)
        # hedef State'in benign oturumunun ilk %20'si kalibrasyon; testten cikar
        bd = s[m_dst & (y == "benign")]
        cut = bd["win_idx"].quantile(CAL_FRAC)
        cal = m_dst & (y == "benign") & (s["win_idx"].to_numpy() <= cut)
        test = m_dst & ~cal
        keep = X.columns[X[m_src].nunique(dropna=False) > 1]
        Xs_df, Xc_df, Xt_df = X.loc[m_src, keep], X.loc[cal, keep], X.loc[test, keep]
        ref_df = pd.concat([Xs_df, Xc_df])
        ref_y = np.concatenate([y[m_src], y[cal]])
        ref_s = np.concatenate([st[m_src], st[cal]])
        Xs_e = baseline_scale(ref_df, ref_y, ref_s, Xs_df, st[m_src])
        Xt_e = baseline_scale(ref_df, ref_y, ref_s, Xt_df, st[test])
        for fam in ("HybridPT", "LGBM"):
            for var, (A, B) in (("a", (Xs_df.to_numpy(np.float32), Xt_df.to_numpy(np.float32))), ("e", (Xs_e, Xt_e))):
                p = Fam(fam, n_est).fit(A, y[m_src]).predict(B)
                r, pc = row({"exp": f"E4T_{src}->{dst}", "variant": var, "model": fam, "fold": -1,
                             "n_train": int(m_src.sum()), "n_test": int(test.sum()), "n_cal_benign": int(cal.sum())},
                            y[test], p, common)
                write(r, pc, common, out_csv, pc_path)
                save_pred(r, s[test], y[test], p)


def e5(n_est, folds, out_csv, pc_path):
    sh, Xh = T.load("host")
    fw = pd.read_parquet(H / "fused_windows.parquet")
    pcols = [c for c in fw.columns if c.startswith("pwr_") and c != "pwr_n"]
    ncols = [c for c in fw.columns if c.startswith("net_")]
    key = ["session", "win_idx"]
    # host + guc
    m = (sh["has_pwr"] == 1).to_numpy()
    s1 = sh[m].reset_index(drop=True)
    P = s1[key].merge(fw[key + pcols], on=key, how="left")[pcols]
    Hh = Xh[m].reset_index(drop=True)
    # host + ag (split_net kat tanimi)
    s2, N = T.load("net")
    H2 = s2[key].merge(fw[key + [c for c in Xh.columns]], on=key, how="left")[list(Xh.columns)]
    for name, s, srcs in (("E5_host+pwr", s1, {"host": Hh, "pwr": P, "host+pwr": pd.concat([Hh, P], axis=1)}),
                          ("E5_host+net", s2, {"host": H2, "net": N, "host+net": pd.concat([H2, N], axis=1)})):
        y = s["label"].to_numpy()
        labels = sorted(set(y))
        for k in folds:
            tr, te = T.fold_masks(s, "main", k)
            for src, X in srcs.items():
                keep = X.columns[X[tr].nunique(dropna=False) > 1]
                for fam in ("LGBM", "XGB"):
                    Xtr, Xte = X.loc[tr, keep].to_numpy(np.float32), X.loc[te, keep].to_numpy(np.float32)
                    cls = np.array(labels)
                    yi = np.searchsorted(cls, y[tr])
                    w = compute_sample_weight("balanced", yi)
                    if fam == "LGBM":
                        mdl = LGBMClassifier(n_estimators=n_est, learning_rate=0.1, n_jobs=NJ, random_state=SEED,
                                             verbose=-1)
                    else:
                        mdl = XGBClassifier(n_estimators=n_est, max_depth=12, learning_rate=0.1, tree_method="hist",
                                            n_jobs=NJ, random_state=SEED, verbosity=0)
                    mdl.fit(Xtr, yi, sample_weight=w)
                    p = cls[np.asarray(mdl.predict(Xte)).astype(int)]
                    r, pc = row({"exp": name, "variant": src, "model": fam, "fold": k, "n_train": int(tr.sum()),
                                 "n_test": int(te.sum()), "n_feat": len(keep)}, y[te], p, labels)
                    write(r, pc, labels, out_csv, pc_path)
                    save_pred(r, s[te], y[te], p)
    # eksiklik sizintisi denetimi: host gorevi, yalnizca kaynak-var bayraklari
    y = sh["label"].to_numpy()
    labels = sorted(set(y))
    F = sh[["has_pwr", "has_net"]].to_numpy(float)
    for k in folds:
        tr, te = T.fold_masks(sh, "main", k)
        dt = DecisionTreeClassifier(random_state=SEED).fit(F[tr], y[tr],
                                                           sample_weight=compute_sample_weight("balanced", y[tr]))
        r, pc = row({"exp": "E5_leak_flags", "variant": "has_pwr+has_net", "model": "DT", "fold": k,
                     "n_train": int(tr.sum()), "n_test": int(te.sum())}, y[te], dt.predict(F[te]), labels)
        write(r, pc, labels, out_csv, pc_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--parts", default="e4,transfer,e5")
    a = ap.parse_args()
    n_est = 20 if a.smoke else 300
    folds = [0] if a.smoke else list(range(5))
    sfx = "_smoke" if a.smoke else ""
    out_csv, pc_path = OUT / f"metrics{sfx}.csv", OUT / f"per_class{sfx}.jsonl"
    for p in (out_csv, pc_path):
        if p.exists():
            p.unlink()
    info = {"script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "smoke": a.smoke,
            "n_est": n_est, "started": datetime.now().isoformat(timespec="seconds")}
    s, X = T.load("host")
    if "e4" in a.parts:
        e4(s, X, n_est, folds, out_csv, pc_path)
    if "transfer" in a.parts:
        e4_transfer(s, X, n_est, out_csv, pc_path)
    if "e5" in a.parts:
        e5(n_est, folds, out_csv, pc_path)
    info["finished"] = datetime.now().isoformat(timespec="seconds")
    (OUT / f"run_info{sfx}.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    log.info("BITTI")


if __name__ == "__main__":
    main()
