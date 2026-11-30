"""E1-E3 ozet tablolari: kat ortalamasi +- std, sisirme (random - main), P-main sinif bazinda F1.

Cikti: results/e1_e3/summary.csv, summary.md
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / "results" / "e1_e3"


def ms(x):
    return f"{np.mean(x):.4f} ± {np.std(x, ddof=1):.4f}" if len(x) > 1 else f"{np.mean(x):.4f}"


def table(df, cols):
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(str(v) for v in r) + " |" for r in df[cols].itertuples(index=False)]
    return "\n".join(md)


def main():
    m = pd.read_csv(E / "metrics_fixed.csv")  # onarilmis (99_fix_metrics_csv.py)
    g = m.groupby(["task", "model", "protocol"])
    agg = g.agg(macro_f1_mean=("macro_f1", "mean"), macro_f1_std=("macro_f1", "std"),
                acc_mean=("accuracy", "mean"), wf1_mean=("weighted_f1", "mean"),
                bacc_mean=("balanced_acc", "mean"), benign_fpr_mean=("benign_fpr", "mean"),
                attack_fnr_mean=("attack_fnr", "mean"), fit_s=("fit_s", "mean"),
                pred_ms=("pred_ms_per_win_batch", "mean"), n_folds=("fold", "nunique")).reset_index()
    agg.to_csv(E / "summary.csv", index=False, encoding="utf-8")

    out = ["# E1–E3 özet (otomatik üretildi: kod/04b_summarize.py)", ""]
    for task in ["host", "power", "net"]:
        rows = []
        for model in m[m.task == task]["model"].unique():
            r = {"model": model}
            for p in ("main", "random"):
                x = m[(m.task == task) & (m.model == model) & (m.protocol == p)]
                r[f"macroF1_{p}"] = ms(x["macro_f1"])
                r[f"acc_{p}"] = f"{x['accuracy'].mean():.4f}"
                r[f"_mf_{p}"] = x["macro_f1"].mean()
            r["Δ(random−main)"] = f"{r['_mf_random'] - r['_mf_main']:+.4f}"
            xm = m[(m.task == task) & (m.model == model) & (m.protocol == "main")]
            r["benignFPR_main"] = f"{xm['benign_fpr'].mean():.4f}" if xm["benign_fpr"].notna().any() else "–"
            r["fit_s"] = f"{xm['fit_s'].mean():.1f}" if xm["fit_s"].notna().any() else "–"
            rows.append(r)
        t = pd.DataFrame(rows).sort_values("_mf_main", ascending=False)
        out += [f"## Görev: {task}", "", table(t, ["model", "macroF1_main", "acc_main", "macroF1_random", "acc_random",
                                                     "Δ(random−main)", "benignFPR_main", "fit_s"]), ""]
    # sinif bazinda (P-main, kat ortalamasi)
    pcs = [json.loads(l) for l in open(E / "per_class.jsonl", encoding="utf-8")]
    for task in ["host", "power", "net"]:
        recs = [p for p in pcs if p["task"] == task and p["protocol"] == "main" and not p["model"].startswith("LEAK")]
        if not recs:
            continue
        d = pd.DataFrame([{**{"model": p["model"], "fold": p["fold"]}, **p["per_class_f1"]} for p in recs])
        pc = d.drop(columns="fold").groupby("model").mean().T.round(3)
        pc.insert(0, "sinif", pc.index)
        out += [f"## Sınıf bazında F1 (P-main, 5 kat ortalaması) — {task}", "", table(pc, list(pc.columns)), ""]
    (E / "summary.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
