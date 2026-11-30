"""E4/E5 ozet: varyant x model macro-F1 (ort +- std), a'ya gore fark ve kat bazli isaret sayisi; aktarim; E5 kaynaklar.

Cikti: results/e4_e5/summary.md
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / "results" / "e4_e5"


def table(rows, cols):
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
    return "\n".join(md)


def main():
    m = pd.read_csv(E / "metrics_fixed.csv")  # onarilmis (99_fix_metrics_csv.py)
    out = ["# E4/E5 özet (kod/05b_summarize.py)", ""]
    e4 = m[m.exp == "E4"]
    rows = []
    for fam in ("HybridPT", "LGBM"):
        base = e4[(e4.model == fam) & (e4.variant == "a")].set_index("fold")["macro_f1"]
        for v in ("a", "b", "c", "d", "e"):
            x = e4[(e4.model == fam) & (e4.variant == v)].set_index("fold")
            d = (x["macro_f1"] - base).dropna()
            rows.append({"model": fam, "varyant": v,
                         "macroF1": f"{x['macro_f1'].mean():.4f} ± {x['macro_f1'].std(ddof=1):.4f}",
                         "acc": f"{x['accuracy'].mean():.4f}",
                         "Δ vs a": f"{d.mean():+.4f}" if v != "a" else "–",
                         "kat (iyi/kötü)": f"{int((d > 0).sum())}/{int((d < 0).sum())}" if v != "a" else "–",
                         "State tahmin acc": f"{x['state_pred_acc'].mean():.4f}" if v == "d" else ""})
    out += ["## E4 — State varyantları (host, P-main, 5 kat)", "",
            table(rows, ["model", "varyant", "macroF1", "acc", "Δ vs a", "kat (iyi/kötü)", "State tahmin acc"]), ""]
    tr = m[m.exp.str.startswith("E4T_")]
    rows = [{"yön": r.exp.replace("E4T_", ""), "model": r.model, "varyant": r.variant, "macroF1": f"{r.macro_f1:.4f}",
             "acc": f"{r.accuracy:.4f}", "benignFPR": f"{r.benign_fpr:.4f}", "n_test": r.n_test} for r in tr.itertuples()]
    out += ["## E4 — idle↔charging aktarımı (ortak sınıflar)", "",
            table(rows, ["yön", "model", "varyant", "macroF1", "acc", "benignFPR", "n_test"]), ""]
    for exp in ("E5_host+pwr", "E5_host+net", "E5_leak_flags"):
        x = m[m.exp == exp]
        rows = []
        for (v, fam), g in x.groupby(["variant", "model"]):
            rows.append({"kaynak": v, "model": fam,
                         "macroF1": f"{g['macro_f1'].mean():.4f} ± {g['macro_f1'].std(ddof=1):.4f}",
                         "acc": f"{g['accuracy'].mean():.4f}"})
        out += [f"## {exp} (P-main, 5 kat)", "", table(rows, ["kaynak", "model", "macroF1", "acc"]), ""]
    pcs = [json.loads(l) for l in open(E / "per_class.jsonl", encoding="utf-8")]
    recs = [p for p in pcs if p["exp"] == "E5_host+net" and p["model"] == "LGBM"]
    if recs:
        d = pd.DataFrame([{"kaynak": p["variant"], "fold": p["fold"], **p["per_class_f1"]} for p in recs])
        pc = d.drop(columns="fold").groupby("kaynak").mean().T.round(3)
        rows = [{"sınıf": i, **{c: pc.loc[i, c] for c in pc.columns}} for i in pc.index]
        out += ["## E5 host+ağ — sınıf bazında F1 (LGBM, P-main ort.)", "", table(rows, ["sınıf"] + list(pc.columns)), ""]
    (E / "summary.md").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
