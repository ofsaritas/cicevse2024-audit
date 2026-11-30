"""Bolme tanimlari (PLAN v2 §7).

Uc gorev tablosu uretir ve her pencereye iki bolme atar:
  - fold_main  : P-main, oturum ici zamansal blok (her oturum 5 ardisik bloga bolunur; blok k = test kati k).
                 Egitimde test blogunun komsusu olan PURGE pencere(ler)i 04_tree.py icinde atilir.
  - fold_random: P-random, sinif-tabakali rastgele 5 kat (yalnizca sisirme olcumu icin).
Gorevler:
  host  : host pencereleri, 16 sinif (slowloris ve 21 Aralik IDLE-CRYPTOJACKING oturumu haric; ikincisi E6 icin ayrilir)
  power : guc ornekleri 5 s pencerelere toplulastirilir (kendi 10 oturumu), 7 sinif
  net   : has_net=1 host pencereleri, yalnizca ag saldiri turu
Cikti: results/hazirlik/split_{host,power,net}.parquet, split_summary.json
"""
import hashlib
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
H = ROOT / "results" / "hazirlik"
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    handlers=[logging.FileHandler(ROOT / "logs" / "03_split.log", encoding="utf-8"),
                              logging.StreamHandler(sys.stdout)])
log = logging.getLogger("split")

K = 5
SEED = 42
HELD_OUT_SESSIONS = {"EVSE-B-IDLE-CRYPTOJACKING"}   # E6 oturumlar-arasi test
EXCLUDE_ATTACKS = {"slowloris"}                       # 8 pencere; ayrica raporlanir
PWR_FEATS = ["shunt_voltage", "bus_voltage_V", "current_mA", "power_mW"]
MIN_NET_WINDOWS = 10


def blocked_folds(df, order_col):
    """Her oturumu zaman sirasinda K ardisik bloga boler."""
    fold = np.empty(len(df), dtype=int)
    for _, idx in df.groupby("session").groups.items():
        sub = df.loc[idx].sort_values(order_col)
        n = len(sub)
        b = np.minimum((np.arange(n) * K) // n, K - 1)
        fold[df.index.get_indexer(sub.index)] = b
    return fold


def random_folds(y):
    f = np.empty(len(y), dtype=int)
    for k, (_, te) in enumerate(StratifiedKFold(K, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y)):
        f[te] = k
    return f


def main():
    fw = pd.read_parquet(H / "fused_windows.parquet")
    meta = ["session", "state", "attack", "group", "interface", "win_idx", "t_start", "t_end", "t_rel",
            "has_pwr", "has_net"]
    summ = {}

    # host
    host = fw[~fw["session"].isin(HELD_OUT_SESSIONS) & ~fw["attack"].isin(EXCLUDE_ATTACKS)].reset_index(drop=True)
    host["label"] = host["attack"]
    host["fold_main"] = blocked_folds(host, "win_idx")
    host["fold_random"] = random_folds(host["label"])
    host[meta + ["label", "fold_main", "fold_random"]].to_parquet(H / "split_host.parquet", index=False)
    held = fw[fw["session"].isin(HELD_OUT_SESSIONS)]
    held[meta].assign(label=held["attack"]).to_parquet(H / "split_host_heldout.parquet", index=False)
    summ["host"] = {"n": len(host), "classes": host["label"].value_counts().to_dict(),
                    "n_sessions": int(host["session"].nunique()), "heldout_n": int(len(held))}

    # power (kendi oturumlari, 5 s pencere)
    ps = pd.read_parquet(H / "power_samples.parquet")
    ps["wstart"] = ps.groupby("session")["t"].transform("min")
    ps["w"] = ((ps["t"] - ps["wstart"]).dt.total_seconds() // 5).astype(int)
    g = ps.groupby(["session", "w"])
    pw = pd.concat([g[PWR_FEATS].mean().add_prefix("pwr_mean_"), g[PWR_FEATS].std().add_prefix("pwr_std_"),
                    g[PWR_FEATS].min().add_prefix("pwr_min_"), g[PWR_FEATS].max().add_prefix("pwr_max_"),
                    g.size().rename("pwr_n"), g["state"].first(), g["attack"].first(), g["t"].min().rename("t_start")],
                   axis=1).reset_index()
    pw = pw[pw["pwr_n"] >= 3].reset_index(drop=True)          # kismi son pencereler
    pw["label"] = pw["attack"]
    pw["win_idx"] = pw["w"]
    pw["fold_main"] = blocked_folds(pw, "win_idx")
    pw["fold_random"] = random_folds(pw["label"])
    pw.to_parquet(H / "split_power.parquet", index=False)
    summ["power"] = {"n": len(pw), "classes": pw["label"].value_counts().to_dict(),
                     "n_sessions": int(pw["session"].nunique())}

    # net (yalnizca ag verisi olan host pencereleri, saldiri turu)
    net = host[host["has_net"] == 1].copy()
    vc = net["label"].value_counts()
    keep = vc[vc >= MIN_NET_WINDOWS].index
    dropped = vc[vc < MIN_NET_WINDOWS].to_dict()
    net = net[net["label"].isin(keep)].reset_index(drop=True)
    net["fold_main"] = blocked_folds(net, "win_idx")
    net["fold_random"] = random_folds(net["label"])
    net[meta + ["label", "fold_main", "fold_random"]].to_parquet(H / "split_net.parquet", index=False)
    summ["net"] = {"n": len(net), "classes": net["label"].value_counts().to_dict(),
                   "dropped_classes_lt_min": dropped, "n_sessions": int(net["session"].nunique())}

    summ["params"] = {"K": K, "seed": SEED, "held_out": sorted(HELD_OUT_SESSIONS), "excluded": sorted(EXCLUDE_ATTACKS),
                      "min_net_windows": MIN_NET_WINDOWS,
                      "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      "created": datetime.now().isoformat(timespec="seconds")}
    (H / "split_summary.json").write_text(json.dumps(summ, indent=2, ensure_ascii=False), encoding="utf-8")
    for k, v in summ.items():
        log.info("%s: %s", k, json.dumps(v, ensure_ascii=False)[:600])


if __name__ == "__main__":
    main()
