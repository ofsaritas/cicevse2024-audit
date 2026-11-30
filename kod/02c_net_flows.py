"""EVSE-B NFStream akis CSV'lerini tek tabloda toplar: etiket dosya adindan, zaman UTC -> yerel (UTC-4).

Kimlik/kisayol sutunlari (IP, MAC, OUI, port, id, zaman damgalari) ozellik listesine alinmaz; yalnizca
hizalama icin `t` (yerel, ilk gorulme) tutulur. DPI alanlari ayri saklanir (ablasyon icin).
Bilinen kusur: EVSE-B-idle-icmp-flood.csv == EVSE-B-charging-icmp-flood.csv (bayt bayt) -> idle kopyasi atilir.
Cikti: results/hazirlik/net_flows_evseb.parquet, net_sessions_evseb.csv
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
SRC = ROOT / "data" / "CICEVSE2024" / "Network Traffic" / "EVSE-B" / "csv"
OUT = ROOT / "results" / "hazirlik"
OUT.mkdir(parents=True, exist_ok=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    handlers=[logging.FileHandler(ROOT / "logs" / "02c_net_flows.log", encoding="utf-8"),
                              logging.StreamHandler(sys.stdout)])
log = logging.getLogger("net")

TZ_OFFSET_H = -4  # Fredericton (AST), Aralik 2023; host 'started on' ile dogrulandi (VERI_OZETI 4a)
DUPLICATE_DROP = {"EVSE-B-idle-icmp-flood.csv"}
ATTACK_MAP = {"aggressive-scan": "aggressive-scan", "os-fingerprinting": "os-fingerprinting",
              "port-scan": "port-scan", "service-detection": "service-detection",
              "service-detection-scan": "service-detection", "syn-stealth": "syn-stealth",
              "syn-stealth-scan": "syn-stealth", "vulnerability-scan": "vuln-scan", "icmp-flood": "icmp-flood",
              "icmp-fragmentation": "icmp-fragmentation", "push-ack-flood": "push-ack-flood",
              "syn-flood": "syn-flood", "synonymous-ip-flood": "synonymous-ip-flood", "tcp-flood": "tcp-flood",
              "udp-flood": "udp-flood"}
ID_COLS = ["id", "expiration_id", "src_ip", "src_mac", "src_oui", "src_port", "dst_ip", "dst_mac", "dst_oui",
           "dst_port", "ip_version", "vlan_id", "tunnel_id", "bidirectional_first_seen_ms",
           "bidirectional_last_seen_ms", "src2dst_first_seen_ms", "src2dst_last_seen_ms",
           "dst2src_first_seen_ms", "dst2src_last_seen_ms"]
DPI_COLS = ["application_name", "application_category_name", "application_is_guessed", "application_confidence",
            "requested_server_name", "client_fingerprint", "server_fingerprint", "user_agent", "content_type"]


def labels(name):
    stem = name[:-4].replace("EVSE-B-", "", 1)
    if stem.startswith("MaliciousEV-"):
        return "charging", "iso15118", ATTACK_MAP[stem[len("MaliciousEV-"):]]
    state, rest = stem.split("-", 1)
    return state.lower(), "ocpp", ATTACK_MAP[rest]


def main():
    parts, sess = [], []
    for p in sorted(SRC.glob("*.csv")):
        if p.name in DUPLICATE_DROP:
            log.info("Atlandi (kopya): %s", p.name)
            continue
        state, iface, attack = labels(p.name)
        d = pd.read_csv(p, low_memory=False)
        d["t"] = pd.to_datetime(d["bidirectional_first_seen_ms"], unit="ms") + pd.Timedelta(hours=TZ_OFFSET_H)
        d["t_last"] = pd.to_datetime(d["bidirectional_last_seen_ms"], unit="ms") + pd.Timedelta(hours=TZ_OFFSET_H)
        d["session"] = "NET-" + p.stem
        d["state"], d["interface"], d["attack"] = state, iface, attack
        d["from_attacker"] = (d["src_ip"] == "192.168.137.85") | (d["dst_ip"] == "192.168.137.85")  # yalnizca analiz
        keep = ["session", "t", "t_last", "state", "interface", "attack", "from_attacker", "protocol"] + \
               [c for c in d.columns if c not in ID_COLS + DPI_COLS + ["session", "t", "t_last", "state", "interface",
                                                                         "attack", "from_attacker", "protocol"]]
        parts.append(d[keep + DPI_COLS])
        sess.append({"session": "NET-" + p.stem, "file": p.name, "state": state, "interface": iface, "attack": attack,
                     "n_flows": len(d), "t_first": str(d["t"].min()), "t_last": str(d["t"].max()),
                     "share_attacker_flows": float(d["from_attacker"].mean())})
        log.info("%-45s %-8s %-9s %-20s n=%7d", p.name, state, iface, attack, len(d))
    out = pd.concat(parts, ignore_index=True)
    for c in DPI_COLS:
        out[c] = out[c].astype(str)
    out.to_parquet(OUT / "net_flows_evseb.parquet", index=False)
    pd.DataFrame(sess).to_csv(OUT / "net_sessions_evseb.csv", index=False, encoding="utf-8")
    (OUT / "net_flows_info.json").write_text(json.dumps({
        "n": len(out), "dropped_duplicates": sorted(DUPLICATE_DROP), "tz_offset_h": TZ_OFFSET_H,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "created": datetime.now().isoformat(timespec="seconds")}, indent=2), encoding="utf-8")
    log.info("Toplam akis %d", len(out))


if __name__ == "__main__":
    main()
