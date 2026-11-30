"""Ham `perf stat -I` host dosyalarini (Host Events/Individual Files) 5 s pencere tablosuna cevirir.

Her pencere: oturum, mutlak baslangic/bitis zamani (yerel saat), State, Attack (normalize), Interface,
~929 olay sayimi ve olay basina coklama yuzdesi ozeti (modele verilmez, kalite icin).
Cikti: results/hazirlik/host_windows.parquet, host_sessions.csv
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
SRC = ROOT / "data" / "CICEVSE2024" / "Host Events" / "Individual Files"
OUT = ROOT / "results" / "hazirlik"
OUT.mkdir(parents=True, exist_ok=True)
(ROOT / "logs").mkdir(exist_ok=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    handlers=[logging.FileHandler(ROOT / "logs" / "02a_host_parse.log", encoding="utf-8"),
                              logging.StreamHandler(sys.stdout)])
log = logging.getLogger("host")

LINE = re.compile(r"^\s*(\d+\.\d+)\s+([\d,]+(?:\.\d+)?|<not counted>|<not supported>)\s+(?:msec\s+)?(\S+)(.*?)(?:\(([\d.]+)%\))?\s*$")

# Dosya adindaki saldiri parcasi -> normalize ad
ATTACK_MAP = {
    "AGRESSIVE-SCAN": "aggressive-scan", "AGGRESSIVE-SCAN": "aggressive-scan",
    "ICMP-FLOOD": "icmp-flood", "ICMP-FRAGMENTATION": "icmp-fragmentation",
    "ICMP-FRAGMENTATION_OLD": "icmp-fragmentation", "ICMP-FRAGEMENTATION-UPDATED": "icmp-fragmentation",
    "OSFINGERPRINTING": "os-fingerprinting", "OSFINGERPINTING": "os-fingerprinting", "OS-SCAN": "os-fingerprinting",
    "PORTSCAN": "port-scan", "PUSH-ACK-FLOOD": "push-ack-flood", "SERVICE-DETECTION": "service-detection",
    "SYN-FLOOD": "syn-flood", "SYN-STEALTH": "syn-stealth", "SYNONYMOUS-IP-FLOOD": "synonymous-ip-flood",
    "TCP-FLOOD": "tcp-flood", "UDP-FLOOD": "udp-flood", "VULNERABILITY-SCAN": "vuln-scan", "SLOWLORIS": "slowloris",
    "CRYPTOJACKING": "cryptojacking", "CRYPTOJACKING2": "cryptojacking", "BACKDOOR_2": "backdoor",
    "BENIGN": "benign", "BENIGN_UPDATED": "benign",
}
GROUP = {"benign": "benign", "cryptojacking": "host-attack", "backdoor": "host-attack",
         "port-scan": "recon", "service-detection": "recon", "os-fingerprinting": "recon",
         "aggressive-scan": "recon", "syn-stealth": "recon", "vuln-scan": "recon", "slowloris": "recon"}


def labels_from_name(name):
    stem = name[:-4].upper().replace("EVSE-B-", "", 1)
    if stem.startswith("MALICIOUSEV-"):
        state, iface, rest = "charging", "iso15118", stem[len("MALICIOUSEV-"):]
    elif stem.startswith("CHARGING-"):
        state, rest = "charging", stem[len("CHARGING-"):]
        iface = None
    elif stem.startswith("IDLE-"):
        state, rest = "idle", stem[len("IDLE-"):]
        iface = None
    else:  # EVSE-B-ICMP-FRAGEMENTATION-UPDATED (charging, birlesik dosyada Charging/icmp-fragmentation)
        state, rest, iface = "charging", stem, "ocpp"
    attack = ATTACK_MAP[rest]
    if iface is None:
        iface = "none" if attack == "benign" else ("any" if GROUP.get(attack) == "host-attack" else "ocpp")
    return state, attack, GROUP.get(attack, "dos"), iface


def parse_file(path):
    with open(path, encoding="utf-8", errors="replace") as fh:
        first = fh.readline()
        m = re.match(r"# started on (.+)$", first.strip())
        start = datetime.strptime(m.group(1).strip(), "%a %b %d %H:%M:%S %Y")
        recs, mux = {}, {}
        n_bad = 0
        for line in fh:
            if not line.strip() or line.startswith("#"):
                continue
            mm = LINE.match(line)
            if not mm:
                n_bad += 1
                continue
            t, val, ev, _, pct = mm.groups()
            ev = ev.replace(":", "_")
            v = np.nan if val.startswith("<") else float(val.replace(",", ""))
            recs.setdefault(t, {})[ev] = v
            if pct is not None:
                mux.setdefault(t, []).append(float(pct))
    rows = []
    for t, d in recs.items():
        d = dict(d)
        d["t_rel"] = float(t)
        p = mux.get(t, [])
        d["q_mux_pct_median"] = float(np.median(p)) if p else np.nan
        d["q_n_events"] = len(recs[t])
        rows.append(d)
    df = pd.DataFrame(rows).sort_values("t_rel").reset_index(drop=True)
    return start, df, n_bad


def main():
    files = sorted(SRC.glob("*.csv"))
    sess, parts = [], []
    for p in files:
        state, attack, group, iface = labels_from_name(p.name)
        start, df, n_bad = parse_file(p)
        full = df["q_n_events"] >= 0.9 * df["q_n_events"].median()   # son yarim pencereyi at
        dropped = int((~full).sum())
        df = df[full].copy()
        df["t_end"] = pd.Timestamp(start) + pd.to_timedelta(df["t_rel"], unit="s")
        df["t_start"] = df["t_end"] - pd.to_timedelta(df["t_rel"].diff().fillna(df["t_rel"].iloc[0]), unit="s")
        sid = p.stem
        df.insert(0, "session", sid)
        df["state"], df["attack"], df["group"], df["interface"] = state, attack, group, iface
        df["win_idx"] = np.arange(len(df))
        parts.append(df)
        sess.append({"session": sid, "file": p.name, "state": state, "attack": attack, "group": group,
                     "interface": iface, "started_on_local": start.isoformat(), "n_windows": len(df),
                     "dropped_partial": dropped, "unparsed_lines": n_bad,
                     "dt_median_s": float(df["t_rel"].diff().median()),
                     "t_first": str(df["t_start"].min()), "t_last": str(df["t_end"].max()),
                     "mux_pct_median": float(df["q_mux_pct_median"].median())})
        log.info("%-45s %-8s %-20s n=%5d dt=%.3f bad=%d", p.name, state, attack, len(df), sess[-1]["dt_median_s"], n_bad)
    allw = pd.concat(parts, ignore_index=True)
    meta = ["session", "t_rel", "t_start", "t_end", "state", "attack", "group", "interface", "win_idx",
            "q_mux_pct_median", "q_n_events"]
    ev_cols = sorted(c for c in allw.columns if c not in meta)
    allw = allw[meta + ev_cols]
    allw.to_parquet(OUT / "host_windows.parquet", index=False)
    pd.DataFrame(sess).to_csv(OUT / "host_sessions.csv", index=False, encoding="utf-8")
    info = {"n_windows": len(allw), "n_event_cols": len(ev_cols), "n_sessions": len(sess),
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "created": datetime.now().isoformat(timespec="seconds")}
    (OUT / "host_windows_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    log.info("Toplam %s", info)


if __name__ == "__main__":
    main()
