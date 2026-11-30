"""Guc CSV'sinde (dakika cozunurlugu) blok ici satir sirasindan ~1 Hz zaman yeniden kurar.

Kural: tam dakikada n satir -> ofset i*60/n; blogun ilk (kismi) dakikasi dakikanin sonuna,
son (kismi) dakikasi basina dayanir (ornekleme araligi = 60/medyan_n).
Cikti: results/hazirlik/power_samples.parquet, power_blocks.csv
"""
import hashlib
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "CICEVSE2024" / "Power Consumption" / "EVSE-B-PowerCombined.csv"
OUT = ROOT / "results" / "hazirlik"
OUT.mkdir(parents=True, exist_ok=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    handlers=[logging.FileHandler(ROOT / "logs" / "02b_power_windows.log", encoding="utf-8"),
                              logging.StreamHandler(sys.stdout)])
log = logging.getLogger("power")

ATTACK_NORM = {"none": "benign", "Backdoor": "backdoor", "syn-stealth": "syn-stealth", "vuln-scan": "vuln-scan",
               "tcp-flood": "tcp-flood", "syn-flood": "syn-flood", "cryptojacking": "cryptojacking"}


def main():
    d = pd.read_csv(SRC)
    d["minute"] = pd.to_datetime(d["time"], format="%m/%d/%Y %H:%M")
    key = d["State"].astype(str) + "|" + d["Attack"].astype(str)
    d["block"] = (key != key.shift()).cumsum()
    parts, blocks = [], []
    for b, g in d.groupby("block", sort=False):
        g = g.copy()
        n_per_min = g.groupby("minute")["minute"].transform("size")
        med = int(g.groupby("minute").size().median())
        step = 60.0 / med
        i = g.groupby("minute").cumcount()
        off = i * 60.0 / n_per_min
        first, last = g["minute"].min(), g["minute"].max()
        partial = n_per_min < med
        m_first = (g["minute"] == first) & partial
        m_last = (g["minute"] == last) & partial
        off[m_first] = 60.0 - (n_per_min[m_first] - i[m_first]) * step
        off[m_last] = i[m_last] * step
        g["t"] = g["minute"] + pd.to_timedelta(off, unit="s")
        assert g["t"].is_monotonic_increasing, b
        g["state"] = g["State"].str.lower()
        g["attack"] = g["Attack"].map(ATTACK_NORM)
        g["session"] = "PWR-" + g["state"] + "-" + g["attack"]
        parts.append(g[["session", "block", "t", "state", "attack", "shunt_voltage", "bus_voltage_V",
                        "current_mA", "power_mW"]])
        blocks.append({"session": g["session"].iloc[0], "block": int(b), "state": g["state"].iloc[0],
                       "attack": g["attack"].iloc[0], "n": len(g), "rows_per_min_median": med,
                       "t_first": str(g["t"].min()), "t_last": str(g["t"].max()),
                       "n_partial_minutes": int(g.loc[partial, "minute"].nunique())})
        log.info("%s", blocks[-1])
    out = pd.concat(parts, ignore_index=True)
    out.to_parquet(OUT / "power_samples.parquet", index=False)
    pd.DataFrame(blocks).to_csv(OUT / "power_blocks.csv", index=False, encoding="utf-8")
    (OUT / "power_samples_info.json").write_text(json.dumps({
        "n": len(out), "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "created": datetime.now().isoformat(timespec="seconds")}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
