"""Makale sekilleri: YALNIZCA results/ altindaki ciktilardan uretir (sayilar 12_tables.py ile ayni kaynaklar).

Sekil 1  pipeline.pdf : denetim ve degerlendirme akisi (C1-C5).
Sekil 2  inflation.pdf: host gorevi, model basina P-main ve P-random macro-F1 (%95 kume bootstrap GA).
                        DL modelleri: 3 tohumun ortalamasi, GA olarak tohum bazli GA'larin en dusuk alt / en yuksek ust
                        siniri (11_stats.py ciktisi).
Sekil 3  delay.pdf    : karar gecikmesi (0/5/10/20 s) ile P-main macro-F1 ve kesif taramalari F1'i (16_m2_context.py,
                        tohum 42), ABi2'nin 5 TCN tohumu, LightGBM referans cizgisi.
Renkler: dataviz referans paleti, kategorik sira 1 (mavi #2a78d6) ve 2 (turuncu #eb6834); ikincil kodlama olarak
isaret sekli (daire / kare) kullanilir, kimlik yalniz renge dayanmaz.
Kullanim: python -I -X utf8 kod/17_figures.py
"""
import importlib.util
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
OUT = ROOT / "tex" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42, "legend.frameon": False})


def _imp(name, fname):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(fname))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ------------------------------------------------------------------ Sekil 1: akis
def pipeline():
    fig, ax = plt.subplots(figsize=(7.4, 3.0))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)
    ax.axis("off")

    def box(x, y, w, h, title, body, tag=None):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc="#f3f2ee",
                                    ec=INK2, lw=0.7))
        ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top", fontsize=6.9, weight="bold", color=INK,
                linespacing=1.1)
        ax.text(x + w / 2, y + h - 1.6 - 3.2 * (title.count("\n") + 1) - 0.8, body, ha="center", va="top",
                fontsize=6.2, color=INK2, linespacing=1.2)
        if tag:
            ax.text(x + w - 0.2, y + h - 0.4, tag, ha="right", va="top", fontsize=6.5, weight="bold", color=BLUE)

    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=8, lw=0.8, color=INK2))

    box(0.5, 4, 15, 32, "Released\nfiles", "Network flows\n(EVSE-A, EVSE-B)\n\nHost HPC and\nkernel events\n\nPower draw\n(EVSE-B)")
    box(20.5, 21, 17, 15, "Re-parse\nraw sources", "defect checklist,\neffect of each defect", "C1")
    box(20.5, 4, 17, 15, "Absolute-time\nalignment", "synchrony map,\naligned derivative", "C2")
    box(42.5, 4, 17, 32, "Tasks and\nprotocols", "host 16 classes,\npower, flows\n\nP-main: temporal\nblocks + purge\n\nP-random,\nchronological,\nstate transfer")
    box(64.5, 21, 16, 15, "Inflation and\nshortcuts", "random vs. temporal;\nports, time stamps,\nrolling features", "C3")
    box(64.5, 4, 16, 15, "Benchmark", "trees, deep models,\ntwo-stage,\nshift-robust training", "C4")
    box(84.5, 4, 15, 32, "Delayed\ndecision", "leakage-free\ncontext +\nstacked TCN\n\ndelay vs.\naccuracy", "C5")
    arrow(16.3, 28, 20.0, 28)
    arrow(16.3, 12, 20.0, 12)
    arrow(38.3, 28, 42.0, 24)
    arrow(38.3, 12, 42.0, 16)
    arrow(60.3, 24, 64.0, 28)
    arrow(60.3, 16, 64.0, 12)
    arrow(80.9, 12, 84.0, 16)
    fig.savefig(OUT / "pipeline.pdf", bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ Sekil 2: sisirme
def inflation():
    c = pd.read_csv(R / "stats" / "ci.csv")
    nice = {"LGBM": "LightGBM", "HybridPT": "Hybrid-PT", "XGB": "XGBoost", "CAT": "CatBoost", "DT": "Decision tree",
            "RF": "Random forest", "ET": "Extra trees", "TCN": "TCN", "GRU": "GRU", "CNN-LSTM": "CNN-LSTM",
            "CNN1D": "1D-CNN", "MLP": "MLP"}
    rows = []
    for m in nice:
        if m in ("TCN", "GRU", "CNN-LSTM", "CNN1D", "MLP"):
            a = c[(c.group == "DL_host_main") & c.name.str.startswith(m + "_s")]
            b = c[(c.group == "DL_host_random") & c.name.str.startswith(m + "_s")]
            rows.append((nice[m], a.macro_f1.mean(), a.lo.min(), a.hi.max(), b.macro_f1.mean(), b.lo.min(), b.hi.max()))
        else:
            a = c[(c.group == "E1_host_main") & (c.name == m)].iloc[0]
            b = c[(c.group == "E1_host_random") & (c.name == m)].iloc[0]
            rows.append((nice[m], a.macro_f1, a.lo, a.hi, b.macro_f1, b.lo, b.hi))
    d = pd.DataFrame(rows, columns=["model", "t", "tlo", "thi", "r", "rlo", "rhi"])
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    yy = np.arange(len(d))[::-1]
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for y, r in zip(yy, d.itertuples()):
        ax.plot([r.t, r.r], [y, y], color=GRID, lw=2.2, solid_capstyle="round", zorder=1)
    ax.errorbar(d.t, yy + 0.12, xerr=[d.t - d.tlo, d.thi - d.t], fmt="o", ms=5, color=BLUE, mec="white", mew=0.8,
                elinewidth=0.9, capsize=0, label="Temporal blocks with purge (P-main)", zorder=3)
    ax.errorbar(d.r, yy - 0.12, xerr=[d.r - d.rlo, d.rhi - d.r], fmt="s", ms=4.5, color=ORANGE, mec="white", mew=0.8,
                elinewidth=0.9, capsize=0, label="Stratified random split (P-random)", zorder=3)
    for y, r in zip(yy, d.itertuples()):
        ax.text(1.003, y, f"{r.r - r.t:+.3f}", va="center", ha="left", fontsize=6.8, color=INK2,
                transform=ax.get_yaxis_transform())
    ax.text(1.003, len(d) - 0.35, "Inflation", va="bottom", ha="left", fontsize=6.8, color=INK, weight="bold",
            transform=ax.get_yaxis_transform())
    ax.set_yticks(yy, d.model)
    ax.axhline(len(d) - 7.5, color=INK2, lw=0.5, ls=(0, (2, 2)))
    ax.set_xlabel("Macro-F1 (host task, 16 classes)")
    ax.set_xlim(0.72, 1.01)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=6.8, handletextpad=0.3, columnspacing=1.2)
    fig.savefig(OUT / "inflation.pdf", bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ Sekil 3: gecikme
def delay():
    S = _imp("stats11", "11_stats.py")
    rng = np.random.default_rng(42)
    labels = sorted(pd.read_parquet(R / "hazirlik" / "split_host.parquet")["label"].unique())
    recon = ["aggressive-scan", "os-fingerprinting", "port-scan", "service-detection", "syn-stealth", "vuln-scan"]

    ri = [labels.index(c) for c in recon]

    def stat(path, which):
        """16 sinif macro-F1 ya da 6 kesif sinifinin F1 ortalamasi (tum test satirlari; 12_tables makrosu ile ayni
        tanim) ve kume bootstrap %95 GA."""
        d = S.prep(pd.read_parquet(path))
        cl = d["cl"].unique()
        tp, fp, fn = S.counts(d, labels, cl)
        cols = ri if which == "recon" else list(range(len(labels)))
        W = S.boot_w(len(cl), rng)
        pt = float(S.macro(tp.sum(0)[cols], fp.sum(0)[cols], fn.sum(0)[cols]))
        bs = S.macro((W @ tp)[:, cols], (W @ fp)[:, cols], (W @ fn)[:, cols])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        return pt, float(lo), float(hi)

    seeds = ["m2_s42", "m2_s1", "m2_s2", "m2_s3", "m2_s4"]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6), sharex=True)
    for ax, which, ttl in ((axs[0], "all", "All 16 classes"), (axs[1], "recon", "Six reconnaissance classes")):
        base = stat(R / "m2_s42" / "preds" / "pmain_base.parquet", which)
        ctx = [stat(R / "m2_s42" / "preds" / f"pmain_A{k}.parquet", which) for k in (0, 1, 2, 4)]
        x = np.array([0, 5, 10, 20])
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.axhspan(base[1], base[2], color=GRID, alpha=0.6, lw=0)
        ax.axhline(base[0], color=INK2, lw=1.0, ls=(0, (3, 2)), label="LightGBM, single window (band: 95% CI)")
        ax.vlines(x, [c[1] for c in ctx], [c[2] for c in ctx], color=BLUE, lw=0.9, zorder=2)
        ax.plot(x, [c[0] for c in ctx], "-o", color=BLUE, ms=5, mec="white", mew=0.8, lw=2, zorder=3,
                label="LightGBM + context (A$k$)")
        ab = [stat(R / s / "preds" / "pmain_ABi2.parquet", which)[0] for s in seeds]
        ax.plot(np.full(len(ab), 10.6), ab, "s", color=ORANGE, ms=4.5, mec="white", mew=0.8, alpha=0.9,
                label="+ bidirectional TCN (ABi2), 5 seeds")
        ax.set_title(ttl, fontsize=8, color=INK, loc="left")
        ax.set_xlim(-1.5, 25.5)
        ax.set_xticks(x, ["0\n(causal)", "5", "10", "20"])
        ax.set_xlabel("Decision delay (s)")
    axs[0].set_ylabel("Macro-F1 under P-main")
    h, lab = axs[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.legend(h, lab, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=6.8, handletextpad=0.3)
    fig.savefig(OUT / "delay.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    pipeline()
    inflation()
    delay()
    print("sekiller:", sorted(p.name for p in OUT.glob("*.pdf")))
