"""M2: zamansal baglam + LightGBM (host gorevi, 16 sinif). Kapili deney; kapi KOSUDAN ONCE asagida sabitlendi.

Ipucu: D2'de onceki pencereyle fark ozelligi LGBM'i 0,866 -> 0,882 yapti (GA'siz ablasyon). Hatalar kesif
taramalarinin birbirine karismasindan geliyor; zamansal baglam bu siniflari ayirabilir mi?
Yontemler (hepsi LGBM, E1 hiperparametreleri, dengeli sample_weight):
  base   LGBM, tek pencere.
  A{k}   base + cok olcekli baglam: egitim katinda gain'e gore secilen TOPN ozellik icin son w in {3,6,12}
         pencerenin ortalama/std'si ve onceki pencereyle fark. k = ileri bakis (pencere): k=0 nedensel; k>0'da
         pencere t+k'da biter ve t+k ile t farki eklenir -> karar k x 5 s gecikir.
  B0     base + nedensel TCN'in (09_dl.TCN, L=6) sinif olasiliklari (stacking). Egitim satirlari icin olasiliklar
         egitim katinin icinde 3 zamansal blokla OOF uretilir; test icin TCN tum egitim katinda egitilir.
  AB0    A0 + B0.
  Bi2    base + CIFT YONLU (bi-causal) TCN olasiliklari: dizi t-3..t+2 (3 gecmis + 2 gelecek pencere), simetrik
         dolgulu genisletilmis evrisim, cikis t'nin konumundan okunur. Karar 2 x 5 = 10 s gecikir.
  ABi2   A2 + Bi2 (ikisi de 2 pencere ileri bakar).
SIZINTI KONTROLU: baglam yalnizca AYNI (oturum, blok) icinde hesaplanir. Blok: P-main'de fold_main (test blogu
komsu bloklardan ozellik almaz; 04_tree purge'u korunur), chrono'da {egitim, ara, test} bolgeleri, aktarimda oturum.
Degerlendirmeler: pmain (5 kat), chrono (R2 jtemp), idle2charging, charging2idle (15_method_feas ile ayni).
KAPI (onceden sabit):
  Nedensel yontemler (A0, B0, AB0): pmain VEYA chrono'da Delta > 0 ve %95 GA alt siniri > 0, VE hicbir
  degerlendirmede GA ust siniri < 0 (hicbir yerde anlamli kayip yok). M1'deki "tek yonde kazanc" acigi kapatildi.
  Ileri bakisli yontemler (A1, A2, A4, Bi2, ABi2): ayni kural; gecene "gecikmeli isletim noktasi" denir, nedensel iddia yapilmaz.
Cikti: results/m2/metrics.csv, pairs.csv, perclass.csv, gate.json, preds/*.parquet, run_info.json
Kullanim: python -I -X utf8 kod/16_m2_context.py [--smoke] [--methods ...]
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
import torch
import torch.nn as nn
from lightgbm import LGBMClassifier
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight, compute_sample_weight

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "m2"
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    handlers=[logging.FileHandler(ROOT / "logs" / "16_m2_context.log", encoding="utf-8"),
                              logging.StreamHandler(sys.stdout)])
log = logging.getLogger("m2")


def _imp(name, fname):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(fname))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


T = _imp("tree04", "04_tree.py")
R = _imp("repro13", "13_repro_lit.py")
S = _imp("stats11", "11_stats.py")
M1 = _imp("m1_15", "15_method_feas.py")
D = _imp("dl09", "09_dl.py")
SEED, NJ, K = 42, T.NJ, 5
TOPN, SCALES = 60, (3, 6, 12)
PAST, FUT = 3, 2       # Bi2: 3 gecmis + 2 gelecek pencere
RECON = ["aggressive-scan", "os-fingerprinting", "port-scan", "service-detection", "syn-stealth", "vuln-scan"]
COLS = ["eval", "method", "fold", "n_train", "n_test", "n_feat", "fit_s", "accuracy", "macro_f1", "recon_f1"]


def emit(row):
    path = OUT / "metrics.csv"
    pd.DataFrame([row]).reindex(columns=COLS).to_csv(path, mode="a", header=not path.exists(), index=False)
    log.info("%s %s f%s n_feat=%s macroF1=%.4f reconF1=%.4f", row["eval"], row["method"], row["fold"],
             row["n_feat"], row["macro_f1"], row["recon_f1"])


def lgbm(n_est, **kw):
    return LGBMClassifier(n_estimators=n_est, learning_rate=0.1, n_jobs=NJ, random_state=SEED, verbose=-1, **kw)


def top_features(X, y, tr):
    m = lgbm(100).fit(X[tr], y[tr], sample_weight=compute_sample_weight("balanced", y[tr]))
    return np.argsort(-m.booster_.feature_importance("gain"))[:TOPN]


def context(X, cols, sess, win, block, k):
    """(oturum, blok) icinde, win sirasinda: w pencerelik ort/std (t+k'da biten) ve fark ozellikleri."""
    df = pd.DataFrame(X[:, cols], columns=[f"f{c}" for c in cols])
    key = pd.Series(sess).astype(str) + "|" + pd.Series(block).astype(str)
    order = np.lexsort((win, key.to_numpy()))
    d = df.iloc[order].reset_index(drop=True)
    g_key = key.iloc[order].reset_index(drop=True)
    g = d.groupby(g_key, sort=False)
    parts = []
    for w in SCALES:
        mu = g.rolling(w, min_periods=1).mean().reset_index(level=0, drop=True).sort_index()
        sd = g.rolling(w, min_periods=1).std().reset_index(level=0, drop=True).sort_index().fillna(0)
        if k:
            mu = mu.groupby(g_key).shift(-k).groupby(g_key).ffill()
            sd = sd.groupby(g_key).shift(-k).groupby(g_key).ffill()
        parts += [mu.add_suffix(f"_m{w}"), sd.add_suffix(f"_s{w}")]
    parts.append((d - g.shift(1)).fillna(0).add_suffix("_d1"))
    if k:
        parts.append((d.groupby(g_key).shift(-k).groupby(g_key).ffill() - d).fillna(0).add_suffix(f"_f{k}"))
    out = np.empty((len(d), sum(p.shape[1] for p in parts)), np.float32)
    out[order] = pd.concat(parts, axis=1).to_numpy(np.float32)
    return out


class BiTCN(nn.Module):
    """09_dl.TCN'in cift yonlu karsiligi: simetrik dolgu (gelecek pencereleri de gorur), cikis konum POS'tan."""

    def __init__(self, d, c, h=128, pos=PAST):
        super().__init__()
        self.pos = pos
        self.p = nn.Linear(d, h)
        self.blocks = nn.ModuleList([nn.Conv1d(h, h, 3, dilation=dl, padding=dl) for dl in (1, 2, 4)])
        self.o = nn.Sequential(nn.Dropout(0.2), nn.Linear(h, c))

    def forward(self, x):
        z = torch.relu(self.p(x)).transpose(1, 2)
        for b in self.blocks:
            z = torch.relu(b(z)) + z
        return self.o(z[:, :, self.pos])


def seq_center(s, block, past=PAST, fut=FUT):
    """Her pencere icin (past+1+fut,) indeks: ayni (oturum, blok) icinde t-past..t+fut; sinirda kenar tekrari."""
    n = past + 1 + fut
    idx = np.empty((len(s), n), dtype=np.int64)
    df = pd.DataFrame({"sess": s["session"].to_numpy(), "blk": block, "w": s["win_idx"].to_numpy(),
                       "i": np.arange(len(s))}).sort_values(["sess", "blk", "w"])
    for _, g in df.groupby(["sess", "blk"], sort=False):
        ii = g["i"].to_numpy()
        pos = np.clip(np.arange(len(ii))[:, None] + np.arange(-past, fut + 1)[None, :], 0, len(ii) - 1)
        idx[ii] = ii[pos]
    return idx


def tcn_proba(Xs, seq, yi, fit_mask, pred_mask, n_cls, epochs, net=None):
    torch.manual_seed(SEED)
    present = np.unique(yi[fit_mask])
    w = np.ones(n_cls)
    w[present] = compute_class_weight("balanced", classes=present, y=yi[fit_mask])
    Xg, Sq, Y = (torch.tensor(a, device=D.DEV) for a in (Xs, seq, yi))
    m = (net or D.TCN)(Xs.shape[1], n_cls).to(D.DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=D.DEV))
    tri = torch.tensor(np.where(fit_mask)[0], device=D.DEV)
    g = torch.Generator(device="cpu").manual_seed(SEED)
    for _ in range(epochs):
        m.train()
        perm = tri[torch.randperm(len(tri), generator=g).to(D.DEV)]
        for b in range(0, len(perm), 256):
            ib = perm[b:b + 256]
            opt.zero_grad()
            lossf(m(Xg[Sq[ib]]), Y[ib]).backward()
            opt.step()
    m.eval()
    pi = torch.tensor(np.where(pred_mask)[0], device=D.DEV)
    with torch.no_grad():
        return torch.cat([m(Xg[Sq[pi[b:b + 2048]]]).softmax(1) for b in range(0, len(pi), 2048)]).cpu().numpy()


def tcn_features(Xdf, s, yi, tr, te, block, n_cls, epochs, bi=False):
    """Egitim satirlari: egitim katinda 3 zamansal blokla OOF; test satirlari: tum egitim katinda egitilen TCN."""
    Xs, _ = D.prep(Xdf, tr)
    P = np.zeros((len(yi), n_cls), np.float32)
    sess, win = s["session"].to_numpy(), s["win_idx"].to_numpy()
    inner = np.full(len(yi), -1)
    inner[tr] = R.blocks(win[tr], sess[tr], k=3)
    seqf, net = (seq_center, BiTCN) if bi else (D.seq_index, None)
    seq_in = seqf(s, block * 10 + inner)                   # baglam ic blok disina tasmaz
    for j in range(3):
        P[tr & (inner == j)] = tcn_proba(Xs, seq_in, yi, tr & (inner != j), tr & (inner == j), n_cls, epochs, net)
    P[te] = tcn_proba(Xs, seqf(s, block), yi, tr, te, n_cls, epochs, net)
    return P


def splits(s, ev, smoke):
    sess = s["session"].to_numpy()
    if ev == "pmain":
        blk = s["fold_main"].to_numpy()
        return [(k, *T.fold_masks(s, "main", k), blk) for k in ([0] if smoke else range(K))]
    if ev == "chrono":
        tr, te = M1.chrono_masks(s)
        return [(0, tr, te, np.where(tr, 0, np.where(te, 2, 1)))]
    st, lab = s["state"].to_numpy(), s["label"].to_numpy()
    common = sorted(set(lab[st == "idle"]) & set(lab[st == "charging"]))
    src, dst = ev.split("2")
    return [(0, (st == src) & np.isin(lab, common), (st == dst) & np.isin(lab, common), np.zeros(len(sess), int))]


def run_method(method, X, Xdf, s, y, tr, te, blk, n_est, epochs, cache):
    sess, win = s["session"].to_numpy(), s["win_idx"].to_numpy()
    parts = [X]
    if method.startswith("A"):
        k = int(method[-1])
        if "top" not in cache:
            cache["top"] = top_features(X, y, tr)
        parts.append(context(X, cache["top"], sess, win, blk, k))
    if "B" in method:
        bi = "Bi" in method
        key = "bitcn" if bi else "tcn"
        if key not in cache:
            cache[key] = tcn_features(Xdf, s, y, tr, te, blk, int(y.max()) + 1, epochs, bi)
        parts.append(cache[key])
    Z = np.hstack(parts)
    t0 = time.time()
    m = lgbm(n_est).fit(Z[tr], y[tr], sample_weight=compute_sample_weight("balanced", y[tr]))
    return m.predict(Z[te]).astype(int).ravel(), Z.shape[1], time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--methods", nargs="+", default=["base", "A0", "A1", "A2", "A4", "B0", "AB0", "Bi2", "ABi2"])
    ap.add_argument("--evals", nargs="+", default=["pmain", "chrono", "idle2charging", "charging2idle"])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42, help="TCN tohumu (LGBM varsayilanlari deterministik)")
    a = ap.parse_args()
    global OUT, SEED
    SEED = a.seed
    if a.smoke:
        OUT = OUT.with_name("m2_smoke")
    elif SEED != 42:
        OUT = OUT.with_name(f"m2_s{SEED}")     # dogrulama kosulari; ana kosu results/m2 (= m2_s42)
    (OUT / "preds").mkdir(parents=True, exist_ok=True)
    for f in [OUT / "metrics.csv", *(OUT / "preds").glob("*.parquet")]:
        f.unlink(missing_ok=True)
    n_est, epochs = (20, 2) if a.smoke else (300, a.epochs)
    info = {"started": datetime.now().isoformat(timespec="seconds"), "args": vars(a), "n_est": n_est,
            "epochs": epochs, "seed": SEED, "topn": TOPN, "scales": SCALES, "tcn_L": D.L,
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    s, Xdf = T.load("host")
    if a.smoke:
        keep = s.groupby("session", group_keys=False).apply(lambda g: g.iloc[: max(20, len(g) // 4)]).index
        s, Xdf = s.loc[keep].reset_index(drop=True), Xdf.loc[keep].reset_index(drop=True)
    Xdf = Xdf[Xdf.columns[Xdf.nunique() > 1]].fillna(0)
    X = Xdf.to_numpy(np.float32)
    labels = np.array(sorted(s["label"].unique()))
    y = np.searchsorted(labels, s["label"].to_numpy())
    rc = [i for i, c in enumerate(labels) if c in RECON]
    for ev in a.evals:
        P = {m: np.full(len(y), -1) for m in a.methods}
        for k, tr, te, blk in splits(s, ev, a.smoke):
            cache = {}
            for method in a.methods:
                p, nf, fs = run_method(method, X, Xdf, s, y, tr, te, blk, n_est, epochs, cache)
                P[method][te] = p
                yt = y[te]
                present = [c for c in rc if (yt == c).any()]
                emit({"eval": ev, "method": method, "fold": k, "n_train": int(tr.sum()), "n_test": int(te.sum()),
                      "n_feat": nf, "fit_s": round(fs, 1), "accuracy": round(float((p == yt).mean()), 4),
                      "macro_f1": round(float(f1_score(yt, p, average="macro")), 4),
                      "recon_f1": round(float(f1_score(yt, p, labels=present, average="macro")), 4)
                      if present else np.nan})
        for method, Pm in P.items():
            m = Pm >= 0
            pd.DataFrame({"session": s["session"][m].to_numpy(), "win_idx": s["win_idx"][m].to_numpy(),
                          "y": labels[y[m]], "p": labels[Pm[m]]}).to_parquet(
                OUT / "preds" / f"{ev}_{method}.parquet", index=False)

    rng = np.random.default_rng(SEED)
    rows, pcs = [], []
    for ev in a.evals:
        base = pd.read_parquet(OUT / "preds" / f"{ev}_base.parquet")
        pt, lo, hi, _, _ = S.ci_single(base, list(labels), rng)
        rows.append({"eval": ev, "a": "base", "b": "-", "macro_f1": round(pt, 4), "lo": round(lo, 4),
                     "hi": round(hi, 4)})
        for method in a.methods:
            d = pd.read_parquet(OUT / "preds" / f"{ev}_{method}.parquet")
            ys = sorted(d["y"].unique())
            for c, v in zip(ys, f1_score(d["y"], d["p"], average=None, labels=ys)):
                pcs.append({"eval": ev, "method": method, "class": c, "f1": round(float(v), 4)})
            if method != "base":
                rows.append({"eval": ev, "a": method, "b": "base", **S.pair(d, base, list(labels), rng)})
    pr = pd.DataFrame(rows)
    pr.to_csv(OUT / "pairs.csv", index=False)
    pd.DataFrame(pcs).to_csv(OUT / "perclass.csv", index=False)
    gate = {}
    for method in [m for m in a.methods if m != "base"]:
        d = pr[pr["a"] == method]
        win_ = d[d["eval"].isin(["pmain", "chrono"])]
        passed = bool(((win_["delta"] > 0) & (win_["lo"] > 0)).any() and (d["hi"] >= 0).all())
        gate[method] = {"passed": passed, "causal": method in ("A0", "B0", "AB0"),
                        "deltas": d[["eval", "delta", "lo", "hi"]].to_dict("records")}
        log.info("KAPI %s: %s", method, "GECTI" if passed else "GECMEDI")
    (OUT / "gate.json").write_text(json.dumps(gate, indent=2), encoding="utf-8")
    info["finished"] = datetime.now().isoformat(timespec="seconds")
    (OUT / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
