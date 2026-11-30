"""metrics.csv onarimi: farkli anahtar kumeleri tek basliga eklendigi icin kayan satirlari duzeltir.

Hata: 04_tree.py ve 05_e4_e5.py, CSV basligini ilk satirin anahtarlarindan yaziyordu; anahtar kumesi farkli
satirlar (LEAK_*, E4T_*, E5_*) header=False ile eklenince sutunlar kaydi. Satir tipi bilindiginden alan sirasi
koddaki sozluk sirasindan yeniden kurulur. Dogrulama: macro_f1 == per_class jsonl'deki sinif F1 ortalamasi.
Cikti: metrics_fixed.csv (orijinal dosyaya dokunulmaz).
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MET = ["macro_f1", "weighted_f1", "accuracy", "balanced_acc"]
BEN = ["benign_fpr", "attack_fnr"]


def fix_e1():
    p = ROOT / "results" / "e1_e3" / "metrics.csv"
    rows = list(csv.reader(open(p, encoding="utf-8")))
    hdr, out = rows[0], []
    for r in rows[1:]:
        if r[3].startswith("LEAK_"):
            keys = ["task", "protocol", "fold", "model", "n_train", "n_test", "n_feat"] + MET
            if len(r) > len(keys):
                keys += BEN
            out.append(dict(zip(keys, r)))
        else:
            out.append(dict(zip(hdr, r)))
    return pd.DataFrame(out).reindex(columns=hdr), p.with_name("metrics_fixed.csv")


def fix_e45():
    p = ROOT / "results" / "e4_e5" / "metrics.csv"
    rows = list(csv.reader(open(p, encoding="utf-8")))
    hdr, out = rows[0], []
    for r in rows[1:]:
        exp = r[0]
        if exp == "E4":
            out.append(dict(zip(hdr, r)))
            continue
        if exp.startswith("E4T_"):
            keys = ["exp", "variant", "model", "fold", "n_train", "n_test", "n_cal_benign"] + MET
        elif exp == "E5_leak_flags":
            keys = ["exp", "variant", "model", "fold", "n_train", "n_test"] + MET
        else:
            keys = ["exp", "variant", "model", "fold", "n_train", "n_test", "n_feat"] + MET
        if len(r) > len(keys):
            keys += BEN
        assert len(r) == len(keys), (exp, len(r), len(keys))
        out.append(dict(zip(keys, r)))
    cols = hdr + [c for c in ["n_cal_benign", "n_feat"] if c not in hdr]
    return pd.DataFrame(out).reindex(columns=cols), p.with_name("metrics_fixed.csv")


def check(df, pc_path, keycols):
    pcs = [json.loads(l) for l in open(pc_path, encoding="utf-8")]
    bad = 0
    for i, (r, p) in enumerate(zip(df.itertuples(index=False), [q for q in pcs])):
        mf = float(getattr(r, "macro_f1"))
        ref = float(np.mean(list(p["per_class_f1"].values())))
        same = all(str(getattr(r, k)) == str(p[k]) for k in keycols)
        if not same or abs(mf - ref) > 1e-3:
            bad += 1
    return bad, len(pcs)


def main():
    d1, o1 = fix_e1()
    d1.to_csv(o1, index=False, encoding="utf-8")
    d2, o2 = fix_e45()
    d2.to_csv(o2, index=False, encoding="utf-8")
    b, n = check(d2, ROOT / "results" / "e4_e5" / "per_class.jsonl", ["exp", "variant", "model", "fold"])
    print("e4_e5 per_class tutarsiz:", b, "/", n)
    b1, n1 = check(d1, ROOT / "results" / "e1_e3" / "per_class.jsonl", ["task", "protocol", "fold", "model"]) \
        if False else (None, None)
    # e1_e3 per_class.jsonl LEAK satirlarini icermez; model satirlari icin kontrol:
    pcs = [json.loads(l) for l in open(ROOT / "results" / "e1_e3" / "per_class.jsonl", encoding="utf-8")]
    m = d1[~d1["model"].str.startswith("LEAK_")].reset_index(drop=True)
    bad = sum(abs(float(m.loc[i, "macro_f1"]) - np.mean(list(p["per_class_f1"].values()))) > 1e-3
              or m.loc[i, "model"] != p["model"] for i, p in enumerate(pcs))
    print("e1_e3 model satirlari per_class tutarsiz:", bad, "/", len(pcs))
    print(d1[d1["model"].str.startswith("LEAK_")].groupby(["task", "protocol", "model"])[["macro_f1", "accuracy"]]
          .apply(lambda g: g.astype(float).mean()).round(4).to_string())
    sys.exit(0)


if __name__ == "__main__":
    main()
