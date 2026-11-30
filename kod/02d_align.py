"""Host pencerelerini (5 s, mutlak yerel zaman) guc ornekleri ve EVSE-B ag akislariyla hizalar.

Eslesme anahtari: (state, attack[, interface]) + zaman ortusmesi. Her host penceresine, [t_start, t_end)
araligina dusen guc ornekleri ve ilk-gorulme zamani bu araliga dusen akislar toplulastirilir.
Kaynak yoksa ozellikler NaN, varlik bayragi 0 (bayrak siniflandiricida yalnizca PLAN K2 kosullariyla kullanilir).
Cikti: results/hazirlik/alignment_table.csv/.md, fused_windows.parquet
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
H = ROOT / "results" / "hazirlik"
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    handlers=[logging.FileHandler(ROOT / "logs" / "02d_align.log", encoding="utf-8"),
                              logging.StreamHandler(sys.stdout)])
log = logging.getLogger("align")

PWR_FEATS = ["shunt_voltage", "bus_voltage_V", "current_mA", "power_mW"]
NET_SUM = ["bidirectional_packets", "bidirectional_bytes", "src2dst_packets", "src2dst_bytes", "dst2src_packets",
           "dst2src_bytes", "bidirectional_syn_packets", "bidirectional_ack_packets", "bidirectional_psh_packets",
           "bidirectional_rst_packets", "bidirectional_fin_packets", "bidirectional_urg_packets"]
NET_MEAN = ["bidirectional_duration_ms", "bidirectional_mean_ps", "bidirectional_max_ps",
            "bidirectional_mean_piat_ms", "src2dst_mean_ps", "dst2src_mean_ps"]


def assign(win_start, win_end, t):
    """t (sirali) ornek zamanlarini pencere indeksine esler; dusmeyenler -1."""
    idx = np.searchsorted(win_start, t, side="right") - 1
    ok = (idx >= 0) & (t < win_end[np.clip(idx, 0, None)])
    return np.where(ok, idx, -1)


def pwr_agg(hw, ps):
    ws, we = hw["t_start"].values, hw["t_end"].values
    ps = ps.sort_values("t")
    k = assign(ws, we, ps["t"].values)
    ps = ps.assign(w=k)[k >= 0]
    if ps.empty:
        return pd.DataFrame(index=hw.index), 0
    g = ps.groupby("w")[PWR_FEATS]
    a = pd.concat([g.mean().add_prefix("pwr_mean_"), g.std().add_prefix("pwr_std_"),
                   g.min().add_prefix("pwr_min_"), g.max().add_prefix("pwr_max_"),
                   ps.groupby("w").size().rename("pwr_n")], axis=1)
    a.index = hw.index[a.index]
    return a, len(ps)


def net_agg(hw, nf):
    ws, we = hw["t_start"].values, hw["t_end"].values
    nf = nf.sort_values("t")
    k = assign(ws, we, nf["t"].values)
    nf = nf.assign(w=k)[k >= 0]
    if nf.empty:
        return pd.DataFrame(index=hw.index), 0
    g = nf.groupby("w")
    a = pd.concat([g.size().rename("net_n_flows"), g[NET_SUM].sum().add_prefix("net_sum_"),
                   g[NET_MEAN].mean().add_prefix("net_mean_"),
                   g["protocol"].nunique().rename("net_n_proto"),
                   (g["protocol"].apply(lambda s: (s == 6).mean())).rename("net_frac_tcp"),
                   (g["protocol"].apply(lambda s: (s == 17).mean())).rename("net_frac_udp"),
                   (g["protocol"].apply(lambda s: (s == 1).mean())).rename("net_frac_icmp")], axis=1)
    a.index = hw.index[a.index]
    return a, len(nf)


def main():
    hw = pd.read_parquet(H / "host_windows.parquet")
    hs = pd.read_csv(H / "host_sessions.csv")
    ps = pd.read_parquet(H / "power_samples.parquet")
    nf = pd.read_parquet(H / "net_flows_evseb.parquet",
                         columns=["session", "t", "state", "interface", "attack", "protocol"] + NET_SUM + NET_MEAN)
    pss = ps.groupby("session").agg(state=("state", "first"), attack=("attack", "first"),
                                    t0=("t", "min"), t1=("t", "max"), n=("t", "size")).reset_index()
    nss = nf.groupby("session").agg(state=("state", "first"), attack=("attack", "first"),
                                    interface=("interface", "first"), t0=("t", "min"), t1=("t", "max"),
                                    n=("t", "size")).reset_index()
    rows, fused = [], []
    for _, s in hs.iterrows():
        w = hw[hw["session"] == s["session"]].copy()
        h0, h1 = w["t_start"].min(), w["t_end"].max()
        rec = {"host_session": s["session"], "state": s["state"], "attack": s["attack"], "interface": s["interface"],
               "host_start": str(h0)[:19], "host_end": str(h1)[:19], "host_windows": len(w)}
        # guc
        cand = pss[(pss.state == s["state"]) & (pss.attack == s["attack"]) & (pss.t1 >= h0) & (pss.t0 <= h1)]
        if len(cand):
            c = cand.iloc[0]
            a, nused = pwr_agg(w, ps[ps.session == c["session"]])
            w = w.join(a)
            ov = (min(h1, c.t1) - max(h0, c.t0)).total_seconds()
            rec.update(pwr_session=c["session"], pwr_start_offset_s=round((c.t0 - h0).total_seconds(), 1),
                       pwr_overlap_s=round(ov, 1), pwr_win_coverage=round(float(a["pwr_n"].reindex(w.index).notna().mean()), 3),
                       pwr_samples_per_win=round(float(a["pwr_n"].median()), 1))
        else:
            other = pss[(pss.state == s["state"]) & (pss.attack == s["attack"])]
            rec.update(pwr_session=("YOK (zaman ortusmuyor: " + other.iloc[0]["session"] + ")") if len(other) else "YOK",
                       pwr_win_coverage=0.0)
        w["has_pwr"] = w.get("pwr_n", pd.Series(index=w.index, dtype=float)).notna().astype(int)
        # ag
        cand = nss[(nss.state == s["state"]) & (nss.attack == s["attack"]) & (nss.interface == s["interface"])
                   & (nss.t1 >= h0) & (nss.t0 <= h1)]
        if len(cand):
            c = cand.iloc[0]
            a, nused = net_agg(w, nf[nf.session == c["session"]])
            w = w.join(a)
            ov = (min(h1, c.t1) - max(h0, c.t0)).total_seconds()
            cov = float(a["net_n_flows"].reindex(w.index).notna().mean()) if len(a) else 0.0
            rec.update(net_session=c["session"], net_start_offset_s=round((c.t0 - h0).total_seconds(), 1),
                       net_overlap_s=round(ov, 1), net_flows_matched=int(nused), net_flows_total=int(c["n"]),
                       net_win_coverage=round(cov, 3))
        else:
            other = nss[(nss.state == s["state"]) & (nss.attack == s["attack"]) & (nss.interface == s["interface"])]
            rec.update(net_session=("YOK (zaman ortusmuyor: " + other.iloc[0]["session"] + ")") if len(other) else "YOK",
                       net_win_coverage=0.0)
        w["has_net"] = w.get("net_n_flows", pd.Series(index=w.index, dtype=float)).notna().astype(int)
        rows.append(rec)
        fused.append(w)
        log.info("%s", rec)
    tab = pd.DataFrame(rows)
    tab.to_csv(H / "alignment_table.csv", index=False, encoding="utf-8")
    cols = ["host_session", "state", "attack", "interface", "host_start", "host_windows",
            "pwr_session", "pwr_start_offset_s", "pwr_win_coverage", "pwr_samples_per_win",
            "net_session", "net_start_offset_s", "net_flows_matched", "net_flows_total", "net_win_coverage"]
    t = tab.reindex(columns=cols).fillna("")
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(str(v) for v in r) + " |" for r in t.itertuples(index=False)]
    (H / "alignment_table.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    fw = pd.concat(fused, ignore_index=True)
    fw.to_parquet(H / "fused_windows.parquet", index=False)
    (H / "fused_windows_info.json").write_text(json.dumps({
        "n_windows": len(fw), "n_cols": fw.shape[1], "has_pwr": int(fw["has_pwr"].sum()),
        "has_net": int(fw["has_net"].sum()),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "created": datetime.now().isoformat(timespec="seconds")}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
