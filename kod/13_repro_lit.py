"""R1-R3: literaturdeki CICEVSE2024 kurulumlarinin rastgele ve zamansal bolmede yeniden uretimi.

Amac: rakip makalelerin bildirdigi skorlarin hangi kismi bolme yonteminden (ve girdideki etiket vekillerinden)
geliyor, kendi koşumuzla olcmek. Yontemleri birebir kopyalamak degil, PROTOKOLU (veri birimi, bolme, girdi alanlari)
olabildigince sadik uretmek. Tum detaylar PDF'lerden okundu (lit/lit/*.pdf).

R1  Ishfaq vd. (EPSR 2027): guc CSV'si (115.298 satir), ikili etiket (benign/attack), 80/20 stratified rastgele.
    Girdi alanlari (Tablo 4, Esitlik 2 ornegi): olcumler + State + Attack-Group.
    Ozellik kumeleri: num (4 olcum) | num+state | num+state+group (ornekteki serilestirme; group = etiket vekili).
    Protokoller: rand = stratified rastgele 5 kat (her kat bir 80/20), temp = oturum ici zamansal 5 blok + 5 s purge.
    Modeller: XGB, LGBM (agac) ve --dl ile DistilBERT + Bi-GRU + dikkat (Ishfaq mimarisi; yalnizca kat 0 = tek 80/20).
R2  Joglekar vd. (IEEE IoT J 2026): host pencereleri (16 sinif), stratified rastgele 60/20/20 (val kullanilmaz).
    jrand: 5 farkli tohumla 60/20 rastgele; jtemp: her oturumda ilk %60 egitim, son %20 test (+1 pencere purge).
    Modeller: XGB (Joglekar'in en iyisi), LGBM.
R3  Benfarhat vd. (IEEE OJVT 2025): yayimlanan birlesik host CSV'si (8.469 satir dogru ayristirilmis, 16 sinif), 80/20.
    rand: stratified rastgele 5 kat; temp: (state, attack, interface) grubunda numerik `time` sirasinda 5 blok + 1 purge.
    Not: birlesik CSV'de oturum kimligi yok; ayni grupta birden fazla oturum varsa blok, goreli zamana gore kurulur.
Istatistik: tahminler birlestirilir; kume bootstrap %95 GA (B=2000), kume ~1 dk (11_stats.py ile ayni mantik).
Cikti: results/repro/metrics.csv, ci.csv, preds/*.parquet, run_info.json
Kullanim: python -I -X utf8 kod/13_repro_lit.py [--parts r1 r2 r3] [--dl] [--smoke]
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
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
H = ROOT / "results" / "hazirlik"
OUT = ROOT / "results" / "repro"
(OUT / "preds").mkdir(parents=True, exist_ok=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    handlers=[logging.FileHandler(ROOT / "logs" / "13_repro_lit.log", encoding="utf-8"),
                              logging.StreamHandler(sys.stdout)])
log = logging.getLogger("repro")


def _imp(name, fname):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(fname))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


T = _imp("tree04", "04_tree.py")
D = _imp("audit06", "06_audit_d.py")
S = _imp("stats11", "11_stats.py")
SEED, NJ, K = 42, T.NJ, 5
PWR = ["shunt_voltage", "bus_voltage_V", "current_mA", "power_mW"]
GROUP = {"benign": "none", "syn-flood": "DoS", "tcp-flood": "DoS", "vuln-scan": "Recon", "syn-stealth": "Recon",
         "backdoor": "Host-attack", "cryptojacking": "Host-attack"}
PURGE_S = 5.0      # R1 temp: test blogunun her iki yanindan atilan egitim suresi (s)
COLS = ["exp", "protocol", "features", "model", "fold", "seed", "n_train", "n_test", "n_classes", "fit_s",
        "accuracy", "macro_f1", "weighted_f1", "f1_attack", "benign_fpr", "majority_acc"]


def metrics(y, p, binary):
    r = {"accuracy": accuracy_score(y, p), "macro_f1": f1_score(y, p, average="macro"),
         "weighted_f1": f1_score(y, p, average="weighted")}
    if binary:
        r["f1_attack"] = f1_score(y, p, pos_label=1)
        b = y == 0
        r["benign_fpr"] = float((p[b] == 1).mean()) if b.any() else np.nan
    r["majority_acc"] = float(pd.Series(y).value_counts(normalize=True).iloc[0])
    return {k: round(float(v), 4) for k, v in r.items()}


def emit(row):
    path = OUT / "metrics.csv"
    pd.DataFrame([row]).reindex(columns=COLS).to_csv(path, mode="a", header=not path.exists(), index=False)
    log.info("%s %s %s %s f%s s%s n_te=%s acc=%.4f macroF1=%.4f", row["exp"], row["protocol"], row["features"],
             row["model"], row["fold"], row["seed"], row["n_test"], row["accuracy"], row["macro_f1"])


def tree(name, n_est, seed):
    if name == "XGB":
        return XGBClassifier(n_estimators=n_est, max_depth=12, learning_rate=0.1, tree_method="hist", n_jobs=NJ,
                             random_state=seed, verbosity=0)
    return LGBMClassifier(n_estimators=n_est, learning_rate=0.1, n_jobs=NJ, random_state=seed, verbose=-1)


def fit_tree(name, n_est, seed, X, yi, tr, te):
    t0 = time.time()
    m = tree(name, n_est, seed).fit(X[tr], yi[tr], sample_weight=compute_sample_weight("balanced", yi[tr]))
    return np.asarray(m.predict(X[te])).astype(int).ravel(), time.time() - t0


def blocks(order, groups, k=K):
    f = np.empty(len(order), int)
    df = pd.DataFrame({"g": groups, "o": order, "i": np.arange(len(order))}).sort_values(["g", "o"], kind="stable")
    for _, sub in df.groupby("g", sort=False):
        n = len(sub)
        f[sub["i"].to_numpy()] = np.minimum((np.arange(n) * k) // n, k - 1)
    return f


def purge_mask(order, groups, te, gap):
    """Test blogu [min,max] araligina (ayni grupta) gap mesafedeki egitim orneklerini isaretler."""
    df = pd.DataFrame({"g": groups, "o": order})
    lim = df[te].groupby("g")["o"].agg(["min", "max"])
    lo = df["g"].map(lim["min"])
    hi = df["g"].map(lim["max"])
    return (lo.notna() & (df["o"] >= lo - gap) & (df["o"] <= hi + gap)).to_numpy()


def save_preds(tag, y, p, cl, labels):
    pd.DataFrame({"y": np.asarray(labels)[y], "p": np.asarray(labels)[p], "cl": cl}).to_parquet(
        OUT / "preds" / f"{tag}.parquet", index=False)


# ---------------------------------------------------------------- R1: Ishfaq (guc, ikili)
def r1_data(smoke):
    ps = pd.read_parquet(H / "power_samples.parquet").reset_index(drop=True)
    if smoke:
        ps = ps.groupby("session", group_keys=False).apply(lambda g: g.iloc[: len(g) // 10]).reset_index(drop=True)
    ps["group"] = ps["attack"].map(GROUP)
    assert ps["group"].notna().all(), ps.loc[ps["group"].isna(), "attack"].unique()
    y = (ps["attack"] != "benign").astype(int).to_numpy()
    tsec = (ps["t"] - ps["t"].min()).dt.total_seconds().to_numpy()
    cl = (ps["session"] + "|" + (tsec // 60).astype(int).astype(str)).to_numpy()
    feats = {"num": ps[PWR].to_numpy(np.float32)}
    st = (ps["state"] == "charging").astype(np.float32).to_numpy()[:, None]
    feats["num+state"] = np.hstack([feats["num"], st])
    gd = pd.get_dummies(ps["group"]).astype(np.float32).to_numpy()
    feats["num+state+group"] = np.hstack([feats["num+state"], gd])
    rf = np.empty(len(y), int)
    for k, (_, te) in enumerate(StratifiedKFold(K, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y)):
        rf[te] = k
    folds = {"rand": rf, "temp": blocks(tsec, ps["session"].to_numpy())}
    return ps, y, tsec, cl, feats, folds


def r1_trees(n_est, smoke):
    ps, y, tsec, cl, feats, folds = r1_data(smoke)
    sess = ps["session"].to_numpy()
    for proto, fold in folds.items():
        for fname, X in feats.items():
            for mname in ("XGB", "LGBM"):
                P = np.empty(len(y), int)
                for k in range(K):
                    te = fold == k
                    tr = ~te & ~purge_mask(tsec, sess, te, PURGE_S) if proto == "temp" else ~te
                    p, fit_s = fit_tree(mname, n_est, SEED, X, y, tr, te)
                    P[te] = p
                    emit({"exp": "R1", "protocol": proto, "features": fname, "model": mname, "fold": k, "seed": SEED,
                          "n_train": int(tr.sum()), "n_test": int(te.sum()), "n_classes": 2, "fit_s": round(fit_s, 2),
                          **metrics(y[te], p, True)})
                emit({"exp": "R1", "protocol": proto, "features": fname, "model": mname, "fold": "pooled",
                      "seed": SEED, "n_train": np.nan, "n_test": len(y), "n_classes": 2, "fit_s": np.nan,
                      **metrics(y, P, True)})
                save_preds(f"R1_{proto}_{fname}_{mname}", y, P, cl, ["benign", "attack"])


def r1_dl(smoke, epochs):
    import torch
    import torch.nn as nn
    from transformers import AutoModel, AutoTokenizer
    dev = torch.device("cuda")
    ps, y, tsec, cl, _, folds = r1_data(smoke)
    sess = ps["session"].to_numpy()
    base = ("shunt_voltage: " + ps["shunt_voltage"].astype(str) + " ; bus_voltage_V: " + ps["bus_voltage_V"].round(3).astype(str)
            + " ; current_mA: " + ps["current_mA"].astype(str) + " ; power_mW: " + ps["power_mW"].astype(str)
            + " ; State: " + ps["state"])
    texts = {"num+state": base, "num+state+group": base + " ; Attack-Group: " + ps["group"]}
    tok = AutoTokenizer.from_pretrained("distilbert/distilbert-base-uncased", local_files_only=True)

    class Net(nn.Module):           # Ishfaq Sekil 2: DistilBERT -> Bi-GRU -> dikkat -> 2 katmanli kafa
        def __init__(self):
            super().__init__()
            self.bert = AutoModel.from_pretrained("distilbert/distilbert-base-uncased", local_files_only=True)
            self.gru = nn.GRU(768, 128, batch_first=True, bidirectional=True)
            self.att = nn.Linear(256, 1)
            self.head = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 2))

        def forward(self, ids, am):
            h = self.bert(input_ids=ids, attention_mask=am).last_hidden_state
            g, _ = self.gru(h)
            a = self.att(g).squeeze(-1).masked_fill(am == 0, -1e4).softmax(-1)
            return self.head((a.unsqueeze(-1) * g).sum(1))

    def focal(logits, t, gamma=2.0):
        ce = nn.functional.cross_entropy(logits, t, reduction="none")
        return ((1 - torch.exp(-ce)) ** gamma * ce).mean()

    def predict(model, ids, am, idx, bs=512):
        model.eval()
        out = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for i in range(0, len(idx), bs):
                j = idx[i:i + bs]
                out.append(model(ids[j].to(dev), am[j].to(dev)).argmax(-1).cpu().numpy())
        return np.concatenate(out)

    for fname, tx in texts.items():
        enc = tok(tx.tolist(), padding="max_length", truncation=True, max_length=64, return_tensors="pt")
        ids, am = enc["input_ids"], enc["attention_mask"]
        for proto, fold in folds.items():
            te = fold == 0                                   # tek 80/20 (Ishfaq)
            tr = ~te & ~purge_mask(tsec, sess, te, PURGE_S) if proto == "temp" else ~te
            tr_idx = np.where(tr)[0]
            tr_i, va_i = train_test_split(tr_idx, test_size=0.1, stratify=y[tr_idx], random_state=SEED)
            torch.manual_seed(SEED)
            model = Net().to(dev)
            opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
            bs = 32
            steps = epochs * ((len(tr_i) + bs - 1) // bs)
            sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-5, total_steps=steps, pct_start=0.3)
            yt = torch.tensor(y)
            best, best_state, bad, t0, ep_done = -1.0, None, 0, time.time(), 0
            rng = np.random.default_rng(SEED)
            for ep in range(epochs):
                model.train()
                perm = rng.permutation(tr_i)
                for i in range(0, len(perm), bs):
                    j = perm[i:i + bs]
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        loss = focal(model(ids[j].to(dev), am[j].to(dev)).float(), yt[j].to(dev))
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    sch.step()
                vf = f1_score(y[va_i], predict(model, ids, am, va_i), average="macro")
                ep_done = ep + 1
                log.info("R1-DL %s %s epoch %d val macroF1=%.4f (%.0f s)", proto, fname, ep_done, vf, time.time() - t0)
                if vf > best:
                    best, bad = vf, 0
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                else:
                    bad += 1
                    if bad >= 2:
                        break
            model.load_state_dict(best_state)
            te_idx = np.where(te)[0]
            p = predict(model, ids, am, te_idx)
            emit({"exp": "R1", "protocol": proto, "features": fname, "model": f"DistilBERT-BiGRU(ep{ep_done})",
                  "fold": 0, "seed": SEED, "n_train": len(tr_i), "n_test": len(te_idx), "n_classes": 2,
                  "fit_s": round(time.time() - t0, 1), **metrics(y[te_idx], p, True)})
            save_preds(f"R1_{proto}_{fname}_DistilBERT-BiGRU_f0", y[te_idx], p, cl[te_idx], ["benign", "attack"])
            del model, opt
            torch.cuda.empty_cache()


# ---------------------------------------------------------------- R2: Joglekar (host, 60/20/20)
def r2(n_est, smoke):
    s, X = T.load("host")
    X = X[X.columns[X.nunique() > 1]].fillna(0).to_numpy(np.float32)
    labels = np.array(sorted(s["label"].unique()))
    y = np.searchsorted(labels, s["label"].to_numpy())
    cl = (s["session"] + "|" + (s["win_idx"] // 12).astype(str)).to_numpy()
    seeds = [SEED] if smoke else [42, 43, 44, 45, 46]
    # zamansal: her oturumda ilk %60 egitim, %60-80 val (kullanilmaz), son %20 test; test sinirindan 1 pencere purge
    pos = s.groupby("session")["win_idx"].rank(method="first").to_numpy() - 1
    n = s.groupby("session")["win_idx"].transform("size").to_numpy()
    q = pos / n
    temp_tr = q < 0.6
    temp_te = q >= 0.8
    first_te = s.assign(q=q)[temp_te].groupby("session")["win_idx"].min()
    near = (s["win_idx"] >= s["session"].map(first_te) - 1).to_numpy() & ~temp_te
    temp_tr &= ~near
    for mname in ("XGB", "LGBM"):
        for sd in seeds:
            idx = np.arange(len(y))
            tr, rest = train_test_split(idx, train_size=0.6, stratify=y, random_state=sd)
            _, te = train_test_split(rest, test_size=0.5, stratify=y[rest], random_state=sd)
            for proto, (trm, tem) in {"jrand": (np.isin(idx, tr), np.isin(idx, te)), "jtemp": (temp_tr, temp_te)}.items():
                p, fit_s = fit_tree(mname, n_est, sd, X, y, trm, tem)
                emit({"exp": "R2", "protocol": proto, "features": "host_windows", "model": mname, "fold": 0,
                      "seed": sd, "n_train": int(trm.sum()), "n_test": int(tem.sum()), "n_classes": len(labels),
                      "fit_s": round(fit_s, 2), **metrics(y[tem], p, False)})
                if sd == SEED:
                    save_preds(f"R2_{proto}_{mname}", y[tem], p, cl[tem], labels)


# ---------------------------------------------------------------- R3: Benfarhat (yayimlanan birlesik CSV, 80/20)
def r3(n_est, smoke):
    d, X, _ = D.parse_combined_proper()
    X = X[X.columns[X.nunique() > 1]].fillna(0).to_numpy(np.float32)
    labels = np.array(sorted(d["attack"].unique()))
    y = np.searchsorted(labels, d["attack"].to_numpy())
    g = (d["state"] + "|" + d["attack"] + "|" + d["interface"]).to_numpy()
    tnum = pd.to_numeric(d["time"], errors="coerce").fillna(-1).to_numpy()
    rank = pd.Series(tnum).groupby(g).rank(method="first").to_numpy() - 1
    cl = pd.Series(g).str.cat((rank // 12).astype(int).astype(str), sep="|").to_numpy()
    rf = np.empty(len(y), int)
    for k, (_, te) in enumerate(StratifiedKFold(K, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y)):
        rf[te] = k
    folds = {"rand": rf, "temp": blocks(rank, g)}
    ks = [0] if smoke else range(K)
    for proto, fold in folds.items():
        for mname in ("XGB", "LGBM"):
            P = np.full(len(y), -1)
            for k in ks:
                te = fold == k
                tr = ~te & ~purge_mask(rank, g, te, 1) if proto == "temp" else ~te
                p, fit_s = fit_tree(mname, n_est, SEED, X, y, tr, te)
                P[te] = p
                emit({"exp": "R3", "protocol": proto, "features": "combined_csv", "model": mname, "fold": k,
                      "seed": SEED, "n_train": int(tr.sum()), "n_test": int(te.sum()), "n_classes": len(labels),
                      "fit_s": round(fit_s, 2), **metrics(y[te], p, False)})
            m = P >= 0
            emit({"exp": "R3", "protocol": proto, "features": "combined_csv", "model": mname, "fold": "pooled",
                  "seed": SEED, "n_train": np.nan, "n_test": int(m.sum()), "n_classes": len(labels), "fit_s": np.nan,
                  **metrics(y[m], P[m], False)})
            save_preds(f"R3_{proto}_{mname}", y[m], P[m], cl[m], labels)


# ---------------------------------------------------------------- GA'lar
def ci_all():
    rng = np.random.default_rng(SEED)
    rows = []
    for f in sorted((OUT / "preds").glob("*.parquet")):
        d = pd.read_parquet(f)
        labels = sorted(set(d["y"]) | set(d["p"]))
        cls = d["cl"].unique()
        tp, fp, fn = S.counts(d, labels, cls)
        W = S.boot_w(len(cls), rng)
        mf = S.macro(W @ tp, W @ fp, W @ fn)
        acc = (W @ tp).sum(1) / (W @ (tp + fn)).sum(1)
        rows.append({"run": f.stem, "n": len(d), "n_clusters": len(cls),
                     "macro_f1": round(float(S.macro(tp.sum(0), fp.sum(0), fn.sum(0))), 4),
                     "macro_lo": round(float(np.percentile(mf, 2.5)), 4), "macro_hi": round(float(np.percentile(mf, 97.5)), 4),
                     "accuracy": round(float(tp.sum() / (tp + fn).sum()), 4),
                     "acc_lo": round(float(np.percentile(acc, 2.5)), 4), "acc_hi": round(float(np.percentile(acc, 97.5)), 4)})
    pd.DataFrame(rows).to_csv(OUT / "ci.csv", index=False)
    log.info("GA: %d kosu -> ci.csv", len(rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="+", default=["r1", "r2", "r3"])
    ap.add_argument("--dl", action="store_true")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    global OUT
    if a.smoke:
        OUT = OUT.with_name("repro_smoke")
        (OUT / "preds").mkdir(parents=True, exist_ok=True)
    n_est = 20 if a.smoke else 300
    info = {"started": datetime.now().isoformat(timespec="seconds"), "args": vars(a), "n_est": n_est, "seed": SEED,
            "purge_s_r1": PURGE_S, "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    if "r1" in a.parts:
        r1_trees(n_est, a.smoke)
    if "r2" in a.parts:
        r2(n_est, a.smoke)
    if "r3" in a.parts:
        r3(n_est, a.smoke)
    if a.dl:
        r1_dl(a.smoke, 1 if a.smoke else a.epochs)
    ci_all()
    info["finished"] = datetime.now().isoformat(timespec="seconds")
    (OUT / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
