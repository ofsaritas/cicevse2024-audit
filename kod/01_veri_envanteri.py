"""CICEVSE2024 veri envanteri: host (HPC+kernel), guc ve ag CSV'lerinin yapisini gercek dosyalardan cikarir.

Cikti: results/veri_envanteri/*.json ve envanter.md
Calistirma: python -I kod/01_veri_envanteri.py
"""
import hashlib
import json
import logging
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "CICEVSE2024"
OUT = ROOT / "results" / "veri_envanteri"
LOGS = ROOT / "logs"
OUT.mkdir(parents=True, exist_ok=True)
LOGS.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.FileHandler(LOGS / "01_veri_envanteri.log", encoding="utf-8"),
              logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("envanter")

LABEL_HINTS = {"state", "attack", "attack-group", "attack_group", "label", "interface", "scenario"}


def sha256(path, limit=None):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def label_cols(df):
    return [c for c in df.columns if c.strip().lower() in LABEL_HINTS]


def numeric_profile(df, skip):
    """Sayisal olmayan hucre iceren satirlari (gomulu baslik vb.) bulur."""
    feat = [c for c in df.columns if c not in skip]
    conv = df[feat].apply(pd.to_numeric, errors="coerce")
    bad_mask = conv.isna() & df[feat].notna()
    bad_rows = bad_mask.any(axis=1)
    conv = conv[~bad_rows]
    const = [c for c in feat if conv[c].nunique(dropna=True) <= 1]
    return {
        "n_feature_cols": len(feat),
        "n_rows_with_non_numeric": int(bad_rows.sum()),
        "non_numeric_row_index_sample": [int(i) for i in np.where(bad_rows)[0][:10]],
        "n_constant_cols_after_clean": len(const),
        "n_nan_cells_after_clean": int(conv.isna().sum().sum()),
        "n_duplicate_rows_after_clean": int(conv.duplicated().sum()),
    }, bad_rows


def time_profile(series):
    s = series.astype(str)
    out = {"examples": s.head(3).tolist() + s.tail(2).tolist()}
    t = pd.to_datetime(s, errors="coerce")
    out["parse_ok_ratio"] = float(t.notna().mean())
    if t.notna().any():
        out["min"], out["max"] = str(t.min()), str(t.max())
        has_sec = s.str.contains(r"\d{1,2}:\d{2}:\d{2}").mean()
        out["ratio_with_seconds"] = float(has_sec)
        d = t.dropna().diff().dt.total_seconds()
        out["diff_s_median"] = float(d.median()) if len(d) else None
        out["n_unique_timestamps"] = int(t.nunique())
    else:
        num = pd.to_numeric(s, errors="coerce")
        if num.notna().mean() > 0.9:
            out["numeric_min"], out["numeric_max"] = float(num.min()), float(num.max())
            out["numeric_diff_median"] = float(num.diff().median())
    return out


def profile_labeled(path, name):
    log.info("Okunuyor: %s", path)
    df = pd.read_csv(path, low_memory=False)
    lc = label_cols(df)
    tcols = [c for c in df.columns if c.strip().lower() in {"time", "timestamp", "ts"}]
    prof, bad = numeric_profile(df, set(lc) | set(tcols))
    res = {"file": str(path.relative_to(DATA)), "bytes": path.stat().st_size, "sha256": sha256(path),
           "shape_raw": list(df.shape), "label_cols": lc, "time_cols": tcols, **prof}
    clean = df[~bad]
    res["shape_clean"] = list(clean.shape)
    res["label_counts"] = {c: clean[c].astype(str).value_counts().to_dict() for c in lc}
    if {"State", "Attack"} <= set(clean.columns) or {"state", "attack"} <= {c.lower() for c in clean.columns}:
        sc = next(c for c in clean.columns if c.lower() == "state")
        ac = next(c for c in clean.columns if c.lower() == "attack")
        res["state_x_attack"] = pd.crosstab(clean[ac].astype(str), clean[sc].astype(str)).to_dict()
    for tc in tcols:
        res[f"time_{tc}"] = time_profile(clean[tc])
    (OUT / f"{name}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return res


def profile_raw_host(folder):
    rows = []
    for p in sorted(folder.glob("*.csv")):
        try:
            head = pd.read_csv(p, nrows=5, low_memory=False)
            n = sum(1 for _ in open(p, "rb")) - 1
            tcols = [c for c in head.columns if c.strip().lower() in {"time", "timestamp"}]
            rows.append({"file": p.name, "bytes": p.stat().st_size, "n_rows": n, "n_cols": head.shape[1],
                         "label_cols": label_cols(head), "first_cols": list(head.columns[:4]),
                         "time_head": head[tcols[0]].astype(str).tolist()[:2] if tcols else None})
        except Exception as e:  # dosya bicimi tutarsizsa kaydet, durma
            rows.append({"file": p.name, "error": repr(e)})
    (OUT / "host_individual_files.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    return rows


def profile_network(folder, name):
    rows = []
    for p in sorted(folder.glob("*.csv")):
        try:
            df = pd.read_csv(p, low_memory=False)
            lc = label_cols(df)
            rows.append({"file": p.name, "bytes": p.stat().st_size, "n_rows": int(df.shape[0]), "n_cols": int(df.shape[1]),
                         "label_cols": lc,
                         "label_values": {c: df[c].astype(str).value_counts().head(5).to_dict() for c in lc},
                         "has_ts_cols": [c for c in df.columns if "first_seen" in c or "last_seen" in c or c.lower() in {"time", "timestamp"}],
                         "columns_hash": hashlib.md5("|".join(df.columns).encode()).hexdigest()[:10]})
        except Exception as e:
            rows.append({"file": p.name, "error": repr(e)})
    (OUT / f"{name}.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    return rows


def main():
    log.info("Basladi %s, betik sha256=%s", datetime.now().isoformat(timespec="seconds"), sha256(__file__))
    targets = sys.argv[1:] or ["host", "power", "network"]
    if "host" in targets:
        profile_labeled(DATA / "Host Events" / "EVSE-B-HPC-Kernel-Events-Combined.csv", "host_combined")
        profile_raw_host(DATA / "Host Events" / "Individual Files")
    if "power" in targets:
        profile_labeled(DATA / "Power Consumption" / "EVSE-B-PowerCombined.csv", "power")
    if "network" in targets:
        for side in ["EVSE-A", "EVSE-B"]:
            f = DATA / "Network Traffic" / side / "csv"
            if f.exists():
                profile_network(f, f"network_{side}")
    log.info("Bitti")


if __name__ == "__main__":
    main()
