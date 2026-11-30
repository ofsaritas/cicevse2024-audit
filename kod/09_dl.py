"""DL baselinelari (GPU, L40S): host gorevi, P-main ve P-random, 5 kat x 3 tohum. PLAN v3 §4.

Modeller: MLP (tek pencere); 1D-CNN, GRU, TCN, CNN-LSTM (son L pencere dizisi).
Dizi baglami yalnizca AYNI oturum ve AYNI kat blogu icindeki onceki pencerelerden alinir (blok disi -> ilk pencere
tekrari ile doldurma); boylece P-main'de komsu bloktan ozellik sizmaz. P-random'da baglam ayni oturumdaki onceki
pencerelerdir (literaturdeki rastgele bolmenin dogal sonucu; sisirme olcumunun parcasi).
On isleme yalnizca egitim katina uyar: sabit sutun atma, sign*log1p, standartlastirma.
Ayar yok: sabit epok, AdamW, dengeli sinif agirlikli CE (agac baselinelariyla ayni politika).
Cikti: results/dl/metrics.csv, per_class.jsonl, preds/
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
from sklearn.utils.class_weight import compute_class_weight

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "dl"
(OUT / "preds").mkdir(parents=True, exist_ok=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    handlers=[logging.FileHandler(ROOT / "logs" / "09_dl.log", encoding="utf-8"),
                              logging.StreamHandler(sys.stdout)])
log = logging.getLogger("DL")
_spec = importlib.util.spec_from_file_location("tree04", Path(__file__).with_name("04_tree.py"))
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
L = 6
COLS = ["task", "protocol", "fold", "seed", "model", "n_train", "n_test", "n_feat", "epochs", "fit_s",
        "macro_f1", "weighted_f1", "accuracy", "balanced_acc", "benign_fpr", "attack_fnr"]


class MLP(nn.Module):
    def __init__(self, d, c):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(d, 512), nn.ReLU(), nn.Dropout(0.2), nn.Linear(512, 256), nn.ReLU(),
                               nn.Dropout(0.2), nn.Linear(256, c))

    def forward(self, x):            # x: (B, L, d) -> son pencere
        return self.f(x[:, -1])


class CNN1D(nn.Module):
    def __init__(self, d, c, h=128):
        super().__init__()
        self.p = nn.Linear(d, h)
        self.c = nn.Sequential(nn.Conv1d(h, h, 3, padding=1), nn.ReLU(), nn.Conv1d(h, h, 3, padding=1), nn.ReLU())
        self.o = nn.Sequential(nn.Dropout(0.2), nn.Linear(h, c))

    def forward(self, x):
        z = self.c(torch.relu(self.p(x)).transpose(1, 2))
        return self.o(z.mean(-1))


class GRUNet(nn.Module):
    def __init__(self, d, c, h=128):
        super().__init__()
        self.p = nn.Linear(d, h)
        self.r = nn.GRU(h, h, num_layers=2, batch_first=True, dropout=0.2)
        self.o = nn.Linear(h, c)

    def forward(self, x):
        z, _ = self.r(torch.relu(self.p(x)))
        return self.o(z[:, -1])


class TCN(nn.Module):
    """Nedensel genisletilmis evrisim bloklari (Bai vd. 2018 tarzi, kucuk)."""

    def __init__(self, d, c, h=128):
        super().__init__()
        self.p = nn.Linear(d, h)
        self.blocks = nn.ModuleList([nn.Conv1d(h, h, 2, dilation=dl) for dl in (1, 2, 4)])
        self.o = nn.Sequential(nn.Dropout(0.2), nn.Linear(h, c))

    def forward(self, x):
        z = torch.relu(self.p(x)).transpose(1, 2)
        for b in self.blocks:
            pad = b.dilation[0]
            z = torch.relu(b(nn.functional.pad(z, (pad, 0)))) + z
        return self.o(z[:, :, -1])


class CNNLSTM(nn.Module):
    def __init__(self, d, c, h=128):
        super().__init__()
        self.p = nn.Linear(d, h)
        self.c = nn.Conv1d(h, h, 3, padding=1)
        self.r = nn.LSTM(h, h, batch_first=True)
        self.o = nn.Linear(h, c)

    def forward(self, x):
        z = torch.relu(self.c(torch.relu(self.p(x)).transpose(1, 2))).transpose(1, 2)
        z, _ = self.r(z)
        return self.o(z[:, -1])


MODELS = {"MLP": MLP, "CNN1D": CNN1D, "GRU": GRUNet, "TCN": TCN, "CNN-LSTM": CNNLSTM}


def seq_index(s, block):
    """Her pencere icin (L,) indeks dizisi: ayni oturum + ayni blok icindeki onceki pencereler."""
    idx = np.empty((len(s), L), dtype=np.int64)
    df = pd.DataFrame({"sess": s["session"].to_numpy(), "blk": block, "w": s["win_idx"].to_numpy(),
                       "i": np.arange(len(s))}).sort_values(["sess", "blk", "w"])
    for _, g in df.groupby(["sess", "blk"], sort=False):
        ii = g["i"].to_numpy()
        for j in range(len(ii)):
            ctx = ii[max(0, j - L + 1): j + 1]
            idx[ii[j]] = np.concatenate([np.full(L - len(ctx), ctx[0]), ctx])
    return idx


def prep(X, tr):
    keep = X.columns[X[tr].nunique(dropna=False) > 1]
    A = X[keep].fillna(0).to_numpy(np.float64)
    A = np.sign(A) * np.log1p(np.abs(A))
    mu, sd = A[tr].mean(0), A[tr].std(0)
    sd[sd == 0] = 1
    return ((A - mu) / sd).astype(np.float32), len(keep)


def train_eval(mname, Xs, seq, y, tr, te, labels, seed, epochs, bs=256):
    torch.manual_seed(seed)
    np.random.seed(seed)
    cls = np.array(labels)
    yi = np.searchsorted(cls, y)
    w = compute_class_weight("balanced", classes=np.arange(len(cls)), y=yi[tr]) if len(set(yi[tr])) == len(cls) \
        else np.ones(len(cls))
    Xg = torch.tensor(Xs, device=DEV)
    S = torch.tensor(seq, device=DEV)
    Y = torch.tensor(yi, device=DEV)
    m = MODELS[mname](Xs.shape[1], len(cls)).to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=DEV))
    tri = torch.tensor(np.where(tr)[0], device=DEV)
    t0 = time.perf_counter()
    g = torch.Generator(device="cpu").manual_seed(seed)
    for _ in range(epochs):
        m.train()
        perm = tri[torch.randperm(len(tri), generator=g).to(DEV)]
        for b in range(0, len(perm), bs):
            ib = perm[b:b + bs]
            opt.zero_grad()
            loss = lossf(m(Xg[S[ib]]), Y[ib])
            loss.backward()
            opt.step()
    fit_s = time.perf_counter() - t0
    m.eval()
    tei = torch.tensor(np.where(te)[0], device=DEV)
    with torch.no_grad():
        p = torch.cat([m(Xg[S[tei[b:b + 2048]]]).argmax(1) for b in range(0, len(tei), 2048)]).cpu().numpy()
    return cls[p], fit_s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--models", default=",".join(MODELS))
    a = ap.parse_args()
    folds = [0] if a.smoke else list(range(5))
    seeds = [0] if a.smoke else [int(x) for x in a.seeds.split(",")]
    epochs = 3 if a.smoke else a.epochs
    sfx = "_smoke" if a.smoke else ""
    path, pcp = OUT / f"metrics{sfx}.csv", OUT / f"per_class{sfx}.jsonl"
    for p in (path, pcp):
        if p.exists():
            p.unlink()
    info = {"script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "smoke": a.smoke,
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", "L": L,
            "epochs": epochs, "seeds": seeds, "started": datetime.now().isoformat(timespec="seconds")}
    s, X = T.load("host")
    y = s["label"].to_numpy()
    labels = sorted(set(y))
    for protocol in ("main", "random"):
        block = s["fold_main"].to_numpy() if protocol == "main" else np.zeros(len(s), int)
        seq = seq_index(s, block)
        for k in folds:
            tr, te = T.fold_masks(s, protocol, k)
            Xs, nf = prep(X, tr)
            for seed in seeds:
                for mname in a.models.split(","):
                    p, fit_s = train_eval(mname, Xs, seq, y, tr, te, labels, seed, epochs)
                    met, pc = T.metrics(y[te], p, labels)
                    r = {"task": "host", "protocol": protocol, "fold": k, "seed": seed, "model": mname,
                         "n_train": int(tr.sum()), "n_test": int(te.sum()), "n_feat": nf, "epochs": epochs,
                         "fit_s": round(fit_s, 1), **{q: round(v, 4) for q, v in met.items()}}
                    pd.DataFrame([r]).reindex(columns=COLS).to_csv(path, mode="a", header=not path.exists(),
                                                                   index=False)
                    with open(pcp, "a", encoding="utf-8") as fh:
                        fh.write(json.dumps({q: r[q] for q in ("protocol", "fold", "seed", "model")} |
                                            {"per_class_f1": pc}) + "\n")
                    if not a.smoke:
                        pd.DataFrame({"session": s["session"].values[te], "win_idx": s["win_idx"].values[te],
                                      "y": y[te], "p": p}).to_parquet(
                            OUT / "preds" / f"host_{protocol}_{mname}_f{k}_s{seed}.parquet", index=False)
                    log.info("%s f%d s%d %-8s macroF1=%.4f acc=%.4f fit=%.1fs", protocol, k, seed, mname,
                             met["macro_f1"], met["accuracy"], fit_s)
    info["finished"] = datetime.now().isoformat(timespec="seconds")
    (OUT / f"run_info{sfx}.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    log.info("BITTI")


if __name__ == "__main__":
    main()
