"""Makale tablolari ve sayi makrolari: YALNIZCA results/ altindaki dogrulanmis ciktilardan uretir.

Cikti: tex/tables/*.tex (tablo govdeleri) ve tex/tables/numbers.tex (\\newcommand makrolari).
Metin sayilari elle yazmak yerine bu makrolari kullanir; boylece her sayi bir kaynak dosyaya baglidir.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
T = ROOT / "tex" / "tables"
T.mkdir(parents=True, exist_ok=True)
MAC = {}


def mac(name, val):
    assert name.isalpha(), name
    MAC[name] = val


def f3(x):
    return f"{x:.3f}"


def ci(pt, lo, hi):
    return f"{pt:.3f} [{lo:.3f}, {hi:.3f}]"


def dci(pt, lo, hi):
    return f"{pt:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def thousands(n):
    return f"{int(n):,}"


BODIES = {}


def write(name, body):
    (T / f"{name}.tex").write_text(body, encoding="utf-8")
    BODIES[name] = body          # tabdefs.tex: tabular icinde genisletilebilir makro olarak kullanilir


def pooled(pattern):
    fs = sorted(Path(pattern).parent.glob(Path(pattern).name))
    return pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True) if fs else None


CI = pd.read_csv(R / "stats" / "ci.csv")
PR = pd.read_csv(R / "stats" / "pairs.csv")
HOST_LABELS = sorted(pd.read_parquet(R / "hazirlik" / "split_host.parquet")["label"].unique())


def ci_row(group, name):
    r = CI[(CI.group == group) & (CI.name == name)]
    return None if r.empty else r.iloc[0]


def pr_row(group, a, b):
    r = PR[(PR.group == group) & (PR.A == a) & (PR.B == b)]
    return None if r.empty else r.iloc[0]


# ------------------------------------------------------------------ veri sayilari
def data_numbers():
    hw = pd.read_parquet(R / "hazirlik" / "host_windows.parquet", columns=["session"])
    hs = pd.read_csv(R / "hazirlik" / "host_sessions.csv")
    info = json.loads((R / "hazirlik" / "host_windows_info.json").read_text())
    pw = pd.read_csv(R / "hazirlik" / "power_blocks.csv")
    ns = pd.read_csv(R / "hazirlik" / "net_sessions_evseb.csv")
    split = json.loads((R / "hazirlik" / "split_summary.json").read_text())
    mac("nHostWindows", thousands(len(hw)))
    mac("nHostEvents", str(info["n_event_cols"]))
    mac("nHostSessions", str(len(hs)))
    mac("nPowerRows", thousands(pw["n"].sum()))
    mac("nPowerBlocks", str(len(pw)))
    mac("nFlowsB", thousands(ns["n_flows"].sum()))
    mac("nHostTaskWindows", thousands(split["host"]["n"]))
    mac("nHostTaskClasses", str(len(split["host"]["classes"])))
    mac("nHostTaskSessions", str(split["host"]["n_sessions"]))
    mac("nHeldOut", thousands(split["host"]["heldout_n"]))
    mac("nPowerTaskWindows", thousands(split["power"]["n"]))
    mac("nNetTaskWindows", thousands(split["net"]["n"]))
    mac("nNetTaskClasses", str(len(split["net"]["classes"])))
    fw = pd.read_parquet(R / "hazirlik" / "fused_windows.parquet", columns=["has_pwr", "has_net"])
    mac("nWinPwr", thousands(fw.has_pwr.sum()))
    mac("nWinNet", thousands(fw.has_net.sum()))
    mac("nWinBoth", thousands((fw.has_pwr & fw.has_net).sum()))


# ------------------------------------------------------------------ hizalama tablosu (sinif bazinda)
def alignment():
    al = pd.read_csv(R / "hazirlik" / "alignment_table.csv")
    rows = []
    for att, g in al.groupby("attack"):
        n = g["host_windows"].sum()
        pc = (g["pwr_win_coverage"].fillna(0) * g["host_windows"]).sum() / n
        nc = (g["net_win_coverage"].fillna(0) * g["host_windows"]).sum() / n
        off = g["net_start_offset_s"].abs().dropna()
        rows.append((att, len(g), n, pc, nc, off.max() if len(off) else np.nan))
    rows.sort(key=lambda r: (-r[3], -r[4], r[0]))
    body = "\n".join(f"{a} & {k} & {thousands(n)} & {pc*100:.0f}\\% & {nc*100:.0f}\\% & "
                     f"{'--' if np.isnan(o) else f'{o:.0f}'} \\\\" for a, k, n, pc, nc, o in rows)
    write("alignment", body)
    po = al["pwr_start_offset_s"].dropna()
    no = al["net_start_offset_s"].dropna()
    mac("pwrOffsetMin", f"{po.min():.0f}")
    mac("pwrOffsetMax", f"{po.max():.0f}")
    mac("netOffsetMin", f"{no.min():.0f}")
    mac("netOffsetMax", f"{no.max():.0f}")
    pcov = al.loc[al.pwr_win_coverage > 0, "pwr_win_coverage"]
    mac("pwrCovMin", f"{pcov.min()*100:.0f}")
    mac("pwrCovMax", f"{pcov.max()*100:.0f}")


# ------------------------------------------------------------------ ana benchmark
TREES = ["LGBM", "XGB", "HybridPT", "CAT", "DT", "RF", "ET"]
DLM = ["TCN", "GRU", "CNN-LSTM", "CNN1D", "MLP"]
NICE = {"LGBM": "LightGBM", "XGB": "XGBoost", "HybridPT": "Hybrid-PT", "CAT": "CatBoost", "DT": "Decision tree",
        "RF": "Random forest", "ET": "Extra trees", "TCN": "TCN", "GRU": "GRU",
        "CNN-LSTM": "CNN-LSTM", "CNN1D": "1D-CNN", "MLP": "MLP"}


def benchmark():
    lines = []
    # en iyi P-main ve _old'suz P-main hucresi kalin (p_aofs tablo kurali)
    bm = max(TREES, key=lambda m: ci_row("E1_host_main", m).macro_f1)
    bs = max((m for m in TREES if ci_row("SENS_no_old_host_main", m) is not None),
             key=lambda m: ci_row("SENS_no_old_host_main", m).macro_f1)
    for m in TREES:
        a = ci_row("E1_host_main", m)
        b = ci_row("E1_host_random", m)
        d = pr_row("E1_inflation_host(random-main)", f"{m}@random", f"{m}@main")
        s = ci_row("SENS_no_old_host_main", m)
        ca = ci(a.macro_f1, a.lo, a.hi)
        cs = '--' if s is None else ci(s.macro_f1, s.lo, s.hi)
        ca = f"\\textbf{{{ca}}}" if m == bm else ca
        cs = f"\\textbf{{{cs}}}" if m == bs else cs
        lines.append(f"{NICE[m]} & {ca} & {ci(b.macro_f1, b.lo, b.hi)} & "
                     f"{dci(d.delta, d.lo, d.hi)} & {cs} \\\\")
    lines.append("\\midrule")
    for m in DLM:
        a = CI[(CI.group == "DL_host_main") & CI.name.str.startswith(m + "_s")]
        b = CI[(CI.group == "DL_host_random") & CI.name.str.startswith(m + "_s")]
        d = PR[(PR.group == "DL_inflation_host(random-main)") & PR.A.str.startswith(m + "_s")]
        lines.append(f"{NICE[m]} & {ci(a.macro_f1.mean(), a.lo.min(), a.hi.max())} & "
                     f"{ci(b.macro_f1.mean(), b.lo.min(), b.hi.max())} & "
                     f"{dci(d.delta.mean(), d.lo.min(), d.hi.max())} & -- \\\\")
        key = m.replace("-", "").replace("1D", "One")
        mac(f"dlMain{key}", f3(a.macro_f1.mean()))
        mac(f"dlInfl{key}", f"{d.delta.mean():+.3f}")
    write("benchmark", "\n".join(lines))
    for m in TREES:
        a = ci_row("E1_host_main", m)
        mac(f"main{m}", f3(a.macro_f1))
        mac(f"main{m}lo", f3(a.lo))
        mac(f"main{m}hi", f3(a.hi))
        mac(f"rand{m}", f3(ci_row("E1_host_random", m).macro_f1))
        d = pr_row("E1_inflation_host(random-main)", f"{m}@random", f"{m}@main")
        mac(f"infl{m}", f"{d.delta:+.3f}")
        s = ci_row("SENS_no_old_host_main", m)
        if s is not None:
            mac(f"noold{m}", f3(s.macro_f1))
    tr = PR[PR.group == "E1_inflation_host(random-main)"]
    mac("inflTreeMin", f"{tr.delta.min():+.3f}")
    mac("inflTreeMax", f"{tr.delta.max():+.3f}")
    dl = PR[(PR.group == "DL_inflation_host(random-main)") & ~PR.A.str.startswith("MLP")]
    g = dl.assign(b=dl.A.str.replace(r"_s\d@random", "", regex=True)).groupby("b").delta.mean()
    mac("inflSeqMin", f"{g.min():+.3f}")
    mac("inflSeqMax", f"{g.max():+.3f}")
    mac("inflSeqLoMin", f"{dl.lo.min():+.3f}")
    for a, b, nm in (("LGBM", "XGB", "LgbmXgb"), ("LGBM", "HybridPT", "LgbmHpt"), ("HybridPT", "XGB", "HptXgb"),
                     ("HybridPT", "DT", "HptDt"), ("LGBM", "CAT", "LgbmCat")):
        r = pr_row("E1_host_main", a, b)
        mac(f"d{nm}", dci(r.delta, r.lo, r.hi))
        mac(f"d{nm}p", f"{r.p_boot_two_sided:.3f}")
    dv = PR[PR.group == "DL_vs_LGBM_host_main"]
    g = dv.assign(b=dv.A.str.replace(r"_s\d", "", regex=True)).groupby("b").delta.mean()
    mac("dlVsLgbmMin", f"{g.max():+.3f}")
    mac("dlVsLgbmMax", f"{g.min():+.3f}")
    mac("dlVsLgbmHiMax", f"{dv.hi.max():+.3f}")
    sens = [(m, ci_row("SENS_no_old_host_main", m).macro_f1 - ci_row("E1_host_main", m).macro_f1)
            for m in ["LGBM", "XGB", "HybridPT", "DT", "RF", "ET"]]
    mac("oldGainMin", f"{min(v for _, v in sens):+.3f}")
    mac("oldGainMax", f"{max(v for _, v in sens):+.3f}")
    r = pr_row("SENS_no_old_host_main", "LGBM", "HybridPT")
    mac("dNoOldLgbmHpt", dci(r.delta, r.lo, r.hi))


# ------------------------------------------------------------------ sinif bazinda F1 (pooled)
def per_class():
    models = {"LGBM": R / "e1_e3" / "preds" / "host_main_LGBM_f*.parquet",
              "HybridPT": R / "e1_e3" / "preds" / "host_main_HybridPT_f*.parquet",
              "XGB": R / "e1_e3" / "preds" / "host_main_XGB_f*.parquet"}
    cols, sup = {}, None
    for m, pat in models.items():
        d = pooled(pat)
        cols[m] = f1_score(d.y, d.p, labels=HOST_LABELS, average=None, zero_division=0)
        sup = d.y.value_counts().reindex(HOST_LABELS).values
    tcn = [pooled(R / "dl" / "preds" / f"host_main_TCN_f*_s{s}.parquet") for s in (0, 1, 2)]
    cols["TCN"] = np.mean([f1_score(d.y, d.p, labels=HOST_LABELS, average=None, zero_division=0) for d in tcn], 0)
    pw = {}
    for task, m in (("power", "LGBM"),):
        d = pooled(R / "e1_e3" / "preds" / f"{task}_main_{m}_f*.parquet")
        pw = dict(zip(sorted(d.y.unique()), f1_score(d.y, d.p, labels=sorted(d.y.unique()), average=None)))
    order = np.argsort(-cols["LGBM"])
    body = "\n".join(f"{HOST_LABELS[i]} & {thousands(sup[i])} & " + " & ".join(f3(cols[m][i]) for m in
                                                                                ("LGBM", "XGB", "HybridPT", "TCN")) +
                     f" & {f3(pw[HOST_LABELS[i]]) if HOST_LABELS[i] in pw else '--'} \\\\" for i in order)
    write("perclass", body)
    hard = [HOST_LABELS[i] for i in order[-4:]]
    mac("hardClasses", ", ".join(h.replace("-", "\\mbox{-}") for h in hard))


# ------------------------------------------------------------------ diger gorevler
def other_tasks():
    lines = []
    for task, nice in (("power", "Power (EVSE-B, 7 classes)"), ("net", "Network (EVSE-B, 11 attack classes)")):
        for m in ("LGBM", "XGB", "RF", "DT"):
            a, b = ci_row(f"E1_{task}_main", m), ci_row(f"E1_{task}_random", m)
            lines.append(f"{nice if m == 'LGBM' else ''} & {NICE[m]} & {ci(a.macro_f1, a.lo, a.hi)} & "
                         f"{ci(b.macro_f1, b.lo, b.hi)} \\\\")
        lines.append("\\midrule")
    write("othertasks", "\n".join(lines[:-1]))
    mac("powerLgbm", f3(ci_row("E1_power_main", "LGBM").macro_f1))
    mac("netLgbm", f3(ci_row("E1_net_main", "LGBM").macro_f1))


# ------------------------------------------------------------------ E4
def e4():
    lines = []
    names = {"a": "(a) state-agnostic", "b": "(b) state as feature", "c": "(c) per-state models, true state",
             "d": "(d) per-state models, predicted state", "e": "(e) state-specific benign baseline scaling"}
    for v in "abcde":
        cells = []
        for fam in ("HybridPT", "LGBM"):
            r = ci_row("E4_host_main", f"{fam}_{v}")
            cells.append(ci(r.macro_f1, r.lo, r.hi))
            if v != "a":
                p = pr_row("E4_variant_vs_a", f"{fam}_{v}", f"{fam}_a")
                cells.append(dci(p.delta, p.lo, p.hi))
            else:
                cells.append("--")
        lines.append(f"{names[v]} & " + " & ".join(cells) + " \\\\")
    write("e4", "\n".join(lines))
    m = pd.read_csv(R / "e4_e5" / "metrics.csv")
    sp = m[(m.exp == "E4") & (m.variant == "d")]["state_pred_acc"].dropna()
    mac("statePredAcc", f"{sp.mean()*100:.2f}")
    tl = []
    for direc, lab in (("idle_to_charging", "idle $\\rightarrow$ charging"), ("charging_to_idle", "charging $\\rightarrow$ idle")):
        for fam in ("HybridPT", "LGBM"):
            for v in "ae":
                r = ci_row(f"E4T_{direc}", f"{fam}_{v}")
                mm = m[(m.exp == f"E4T_{direc.replace('_to_', '->')}") & (m.model == fam) & (m.variant == v)].iloc[0]
                tl.append(f"{lab} & {NICE[fam]} & ({v}) & {ci(r.macro_f1, r.lo, r.hi)} & {mm.benign_fpr:.3f} & "
                          f"{mm.attack_fnr:.3f} \\\\")
    write("e4transfer", "\n".join(tl))
    t = CI[CI.group.str.startswith("E4T_")]
    mac("transferMin", f3(t.macro_f1.min()))
    mac("transferMax", f3(t.macro_f1.max()))


# ------------------------------------------------------------------ E5 + D3
def e5():
    lines = []
    for exp, srcs, lab in (("E5_hostpluspwr", ("host", "pwr", "hostpluspwr"), ("host", "power", "host + power")),
                           ("E5_hostplusnet", ("host", "net", "hostplusnet"), ("host", "network", "host + network"))):
        for fam in ("LGBM", "XGB"):
            cells = []
            for s in srcs:
                r = ci_row(exp, f"{fam}_{s}")
                cells.append(ci(r.macro_f1, r.lo, r.hi))
            p = pr_row(exp, f"{fam}_{srcs[2]}", f"{fam}_host")
            name = "Benign and host attacks (3)" if exp == "E5_hostpluspwr" else "Network attacks (11)"
            lines.append(f"{name if fam == 'LGBM' else ''} & {NICE[fam]} & " + " & ".join(cells) +
                         f" & {dci(p.delta, p.lo, p.hi)} \\\\")
            mac(f"fuse{'Pwr' if 'pwr' in exp else 'Net'}{fam}", dci(p.delta, p.lo, p.hi))
    write("e5", "\n".join(lines))
    d3 = pd.read_csv(R / "d_audit" / "d3_net_coverage_recall.csv", index_col=0)
    d3 = d3.sort_values("effective_session_recall", ascending=False)
    body = "\n".join(f"{i} & {'--' if pd.isna(r.recall_on_covered) else f3(r.recall_on_covered)} & "
                     f"{r.coverage*100:.0f}\\% & {f3(r.effective_session_recall)} \\\\" for i, r in d3.iterrows()
                     if i != "slowloris")
    write("d3", body)
    fl = d3.loc[["push-ack-flood", "syn-flood", "synonymous-ip-flood", "tcp-flood"]]
    mac("floodCovMin", f"{fl.coverage.min()*100:.0f}")
    mac("floodCovMax", f"{fl.coverage.max()*100:.0f}")
    mac("floodEffMin", f"{fl.effective_session_recall.min()*100:.0f}")
    mac("floodEffMax", f"{fl.effective_session_recall.max()*100:.0f}")


# ------------------------------------------------------------------ E6, E7, D1, D2, D4, D5, cost
def e6_e7():
    det = pd.read_csv(R / "e6_e7" / "e6_detail.csv")
    rows = []
    for v, g in det.groupby("variant", sort=False):
        top = json.loads(g[g.model == "LGBM"].iloc[0]["top_preds"])
        k = next(iter(top))
        sess = v.replace("test=", "").replace("_", "\\_")
        rows.append(f"{sess} & {g.n_test.iloc[0]} & " +
                    " & ".join(f3(g[g.model == m].target_recall.iloc[0]) for m in ("LGBM", "XGB", "HybridPT")) +
                    f" & {k} ({top[k]*100:.0f}\\%) \\\\")
    write("e6", "\n".join(rows))
    m = pd.read_csv(R / "e6_e7" / "metrics.csv")
    e7 = m[m.exp.isin(["E7", "E7net"])].groupby(["exp", "variant"], sort=False).agg(
        mf=("macro_f1", "mean"), sd=("macro_f1", "std"), nf=("n_feat", "mean")).reset_index()
    base = e7[(e7.exp == "E7") & (e7.variant == "base")].mf.iloc[0]
    nb = e7[(e7.exp == "E7net") & (e7.variant == "net_base")].mf.iloc[0]
    nice = {"base": "All host events (reference)", "no_sample_weight": "Without inverse-frequency weights",
            "window_15s": "15\\,s windows", "window_30s": "30\\,s windows", "net_base": "Network features (reference)",
            "net+dpi": "Network + DPI application mix"}
    rows = []
    for r in e7.itertuples():
        lab = nice.get(r.variant)
        if lab is None:
            if r.variant.startswith("hpc_only"):
                lab = f"HPC counters only ({r.variant.split('(')[1][:-1]})"
            elif r.variant.startswith("kernel_only"):
                lab = f"Kernel events only ({r.variant.split('(')[1][:-1]})"
            elif r.variant.startswith("drop_time_corr"):
                lab = f"Without time-correlated counters ({r.variant.split('(')[1][:-1]} removed)"
            else:
                lab = r.variant
        ref = base if r.exp == "E7" else nb
        rows.append(f"{lab} & {r.mf:.3f} $\\pm$ {r.sd:.3f} & {'--' if r.variant in ('base', 'net_base') else f'{r.mf-ref:+.3f}'} \\\\")
    write("e7", "\n".join(rows))
    hp = e7[e7.variant.str.startswith("hpc_only")].mf.iloc[0]
    kn = e7[e7.variant.str.startswith("kernel_only")].mf.iloc[0]
    mac("hpcOnly", f3(hp))
    mac("kernelOnly", f3(kn))


def d_audit():
    d = pd.read_csv(R / "d_audit" / "metrics.csv")
    g = d[d.exp == "D1"].groupby(["variant", "model"]).agg(n=("n", "first"), k=("n_classes", "first"),
                                                         bd=("has_backdoor", "first"), mf=("macro_f1", "mean"),
                                                         wf=("weighted_f1", "mean")).reset_index()
    nice = {"a_naive_with_time": "Read as published (pandas reader), time kept",
            "b_naive_no_time": "Read as published, time dropped",
            "c_naive_filtered": "Read as published, filtered to known labels",
            "d_combined_proper": "Combined file, both blocks parsed, labels normalised"}
    rows = []
    for v in nice:
        x = g[g.variant == v]
        bd = "yes" if bool(x.bd.iloc[0]) else ("lost" if v == "c_naive_filtered" else "as ``0''")
        rows.append(f"{nice[v]} & {thousands(x.n.iloc[0])} & {x.k.iloc[0]} & {bd} & " +
                    " & ".join(f"{x[x.model == m].mf.iloc[0]:.3f} / {x[x.model == m].wf.iloc[0]:.3f}" for m in ("LGBM", "XGB", "RF")) + " \\\\")
    for proto, lab in (("random", "Raw parsing (this study), P-random"), ("main", "Raw parsing (this study), P-main")):
        cells = []
        for m in ("LGBM", "XGB", "RF"):
            cells.append(f3(ci_row(f"E1_host_{proto}", m).macro_f1) + " / --")
        rows.append(f"{lab} & {thousands(json.loads((R / 'hazirlik' / 'split_summary.json').read_text())['host']['n'])} & 16 & yes & " + " & ".join(cells) + " \\\\")
    write("d1", "\n".join(rows))
    a = g[(g.variant.isin(["a_naive_with_time", "b_naive_no_time"])) & (g.model == "LGBM")].mf.mean()
    dd = g[(g.variant == "d_combined_proper") & (g.model == "LGBM")].mf.iloc[0]
    mac("naiveLgbm", f3(g[(g.variant == "b_naive_no_time") & (g.model == "LGBM")].mf.iloc[0]))
    mac("properLgbm", f3(dd))
    mac("naiveWfMin", f3(g.wf.min()))
    mac("naiveWfMax", f3(g.wf.max()))
    adj = pd.read_csv(R / "d_audit" / "d2_adjacency.csv")
    mac("adjMedian", f"{adj.frac_true_consecutive.median()*100:.0f}")
    d2 = d[d.exp == "D2"].groupby("variant").macro_f1.mean()
    mac("lagGainRaw", f"{d2['raw_true_order:with_lag'] - d2['raw_true_order:no_lag']:+.3f}")
    mac("lagGainComb", f"{d2['combined_file_order:with_lag'] - d2['combined_file_order:no_lag']:+.3f}")
    d4 = json.loads((R / "d_audit" / "d4_duplicate_icmp.json").read_text())
    mac("dupIdentical", str(d4["identical_rows"]))
    mac("dupCopyFrac", f"{d4['random_split_frac_test_flows_with_exact_copy_in_train_mean']*100:.0f}")
    d5 = pd.read_csv(R / "d_audit" / "d5_macro_vs_weighted.csv")
    mac("gapMedian", f"{d5.gap_weighted_minus_macro.median():.3f}")
    mac("gapMax", f"{d5.gap_weighted_minus_macro.max():.3f}")


def cost():
    c = pd.read_csv(R / "e8_cost" / "cost.csv")
    rows = []
    for r in c.itertuples():
        rows.append(f"{NICE.get(r.model, r.model)} & {r.size_kb:,.0f} & {r.lat_median_ms:.3f} & {r.lat_p99_ms:.3f} \\\\")
    write("cost", "\n".join(rows))
    h = c[c.model == "HybridPT"].iloc[0]
    mac("hptBenignMs", f"{h.stage1_only_median_ms:.3f}")
    mac("hptAttackMs", f"{h.stage1_2_median_ms:.3f}")
    lg = c[c.model == "LGBM"].iloc[0].lat_median_ms
    xg = c[c.model == "XGB"].iloc[0].lat_median_ms
    mac("lgbmMs", f"{lg:.3f}")
    mac("xgbMs", f"{xg:.3f}")
    a = 0.01
    exp = (1 - a) * h.stage1_only_median_ms + a * h.stage1_2_median_ms
    mac("hptExpMsOnePct", f"{exp:.3f}")
    mac("speedupLgbm", f"{lg/exp:.1f}")


def network_and_combined():
    """Ag dosyalari ozetleri ve birlesik host CSV satirlarinin ham pencerelerde bulunma orani (kaydedilir)."""
    A = json.loads((R / "veri_envanteri" / "network_EVSE-A.json").read_text(encoding="utf-8"))
    Bn = json.loads((R / "veri_envanteri" / "network_EVSE-B.json").read_text(encoding="utf-8"))
    mac("nFlowsA", thousands(sum(r["n_rows"] for r in A)))
    mac("nFlowsBraw", thousands(sum(r["n_rows"] for r in Bn)))
    mac("nBenignA", str(sum(r["n_rows"] for r in A if "enign" in r["file"])))
    mac("nFilesA", str(len(A)))
    mac("nFilesB", str(len(Bn)))
    flood = [r["n_rows"] for r in A + Bn if any(k in r["file"].lower() for k in
                                                 ("syn-flood", "tcp-flood", "push-ack", "synonymous"))]
    mac("floodCapMin", thousands(min(flood)))
    mac("floodCapMax", thousands(max(flood)))
    hc = json.loads((R / "veri_envanteri" / "host_combined.json").read_text(encoding="utf-8"))
    mac("nCombinedRaw", thousands(hc["shape_raw"][0]))
    lc = json.loads((R / "d_audit" / "d1_naive_label_counts.json").read_text(encoding="utf-8"))
    mac("nNaiveZero", thousands(lc["0"]))
    mac("nNaiveLabels", str(len(lc)))
    # birlesik CSV satirlari ham pencerelerde var mi (5 olay vektoru ile esleme)
    import importlib.util
    sp = importlib.util.spec_from_file_location("aud06", Path(__file__).with_name("06_audit_d.py"))
    M = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(M)
    d, _, _ = M.parse_combined_proper()
    hw = pd.read_parquet(R / "hazirlik" / "host_windows.parquet")
    ev = ["instructions", "cpu-cycles", "raw_syscalls_sys_enter", "sched_sched_switch", "kmem_kfree"]
    for e in ev:
        d[e] = pd.to_numeric(d[e], errors="coerce")
    rows = []
    for (st, at, it), cc in d.groupby(["state", "attack", "interface"]):
        # arayuz yalnizca ag saldirilarinda (ocpp/iso15118) ayirt edici; birlesik dosya host saldirilarinda
        # 'none'/'any' degerlerini tutarsiz kullaniyor
        ss = hw[(hw.state == st) & (hw.attack == at)]
        if it in ("ocpp", "iso15118"):
            ss = ss[ss.interface == it]
        keys = set(map(tuple, ss[ev].values.tolist()))
        found = sum(tuple(r) in keys for r in cc[ev].values.tolist())
        rows.append({"state": st, "attack": at, "interface": it, "n_combined": len(cc), "found_in_raw": found})
    fr = pd.DataFrame(rows)
    fr.to_csv(R / "d_audit" / "combined_rows_found_in_raw.csv", index=False, encoding="utf-8")
    ib = fr[(fr.state == "idle") & (fr.attack == "benign")].iloc[0]
    mac("idleBenignFound", thousands(ib.found_in_raw))
    mac("idleBenignTotal", thousands(ib.n_combined))
    rest = fr[~((fr.state == "idle") & (fr.attack == "benign"))]
    mac("otherFoundPct", f"{rest.found_in_raw.sum() / rest.n_combined.sum() * 100:.1f}")
    ci_ = json.loads((R / "e8_cost" / "run_info.json").read_text(encoding="utf-8"))
    mac("costCpus", str(ci_["n_cpu"]))


def repro():
    """R1-R3: yayimlanmis kurulumlarin yeniden uretimi (kod/13_repro_lit.py -> results/repro/)."""
    c = pd.read_csv(R / "repro" / "ci.csv").set_index("run")
    m = pd.read_csv(R / "repro" / "metrics.csv")

    def cell(run, acc=False):
        r = c.loc[run]
        s = ci(r.macro_f1, r.macro_lo, r.macro_hi)
        return f"{r.accuracy:.3f} / {s}" if acc else s

    # yayimlanan degerler: md/LITERATUR_CICEVSE2024.md S7 (tam metin)
    rows = [
        r"\multicolumn{3}{@{}l}{\emph{Joglekar et al.~\cite{joglekar2026hybrid}: host, 16 classes, 60/20/20; reported acc.\ 0.966, macro-F1 0.853}} \\",
        f"XGBoost & {cell('R2_jrand_XGB', True)} & {cell('R2_jtemp_XGB', True)} \\\\",
        f"LightGBM & {cell('R2_jrand_LGBM', True)} & {cell('R2_jtemp_LGBM', True)} \\\\",
        r"\midrule",
        r"\multicolumn{3}{@{}l}{\emph{Benfarhat et al.~\cite{benfarhat2025tcn}: released host CSV, 80/20; reported acc.\ 0.939}} \\",
        f"XGBoost & {cell('R3_rand_XGB', True)} & {cell('R3_temp_XGB', True)} \\\\",
        f"LightGBM & {cell('R3_rand_LGBM', True)} & {cell('R3_temp_LGBM', True)} \\\\",
        r"\midrule",
        r"\multicolumn{3}{@{}l}{\emph{Ishfaq et al.~\cite{ishfaq2027distilbert}: power, benign vs.\ attack, 80/20; reported acc.\ 0.94}} \\",
        f"XGBoost & {cell('R1_rand_num+state_XGB', True)} & {cell('R1_temp_num+state_XGB', True)} \\\\",
        f"DistilBERT-BiGRU & {cell('R1_rand_num+state_DistilBERT-BiGRU_f0', True)} & {cell('R1_temp_num+state_DistilBERT-BiGRU_f0', True)} \\\\",
        f"Any model, with Attack-Group & {cell('R1_rand_num+state+group_XGB', True)} & {cell('R1_temp_num+state+group_XGB', True)} \\\\",
    ]
    write("repro", "\n".join(rows))

    def p(run):
        return c.loc[run].macro_f1

    mac("reproJogXGBrand", f3(p("R2_jrand_XGB")))
    mac("reproJogXGBtemp", f3(p("R2_jtemp_XGB")))
    mac("reproJogXGBdrop", f"{(p('R2_jtemp_XGB') - p('R2_jrand_XGB')):+.3f}")
    mac("reproJogLGBMdrop", f"{(p('R2_jtemp_LGBM') - p('R2_jrand_LGBM')):+.3f}")
    mac("reproJogXGBaccRand", f3(c.loc["R2_jrand_XGB"].accuracy))
    mac("reproJogXGBaccTemp", f3(c.loc["R2_jtemp_XGB"].accuracy))
    j = m[(m.exp == "R2") & (m.protocol == "jrand") & (m.model == "XGB")]
    mac("reproJogSeeds", str(j.seed.nunique()))
    mac("reproJogSeedSd", f3(j.macro_f1.std()))
    mac("reproBenXGBdrop", f"{(p('R3_temp_XGB') - p('R3_rand_XGB')):+.3f}")
    mac("reproBenXGBmacro", f3(p("R3_rand_XGB")))
    mac("reproBenXGBacc", f3(c.loc["R3_rand_XGB"].accuracy))
    d = [p(f"R1_temp_num+state_{k}") - p(f"R1_rand_num+state_{k}") for k in ("XGB", "LGBM")]
    mac("reproIshMaxDiff", f3(max(abs(x) for x in d)))
    dl = m[(m.exp == "R1") & (m.protocol == "rand") & (m.features == "num+state") & m.model.str.startswith("Distil")]
    mac("reproIshMajority", f3(dl.majority_acc.iloc[0]))
    mac("reproIshDLacc", f3(c.loc["R1_rand_num+state_DistilBERT-BiGRU_f0"].accuracy))
    mac("reproIshDLfpr", f"{dl.benign_fpr.iloc[0]:.2f}")
    t = m[(m.exp == "R1") & (m.protocol == "rand") & (m.features == "num+state") & m.model.isin(["XGB", "LGBM"])]
    mac("reproIshTreeFprMin", f"{t.groupby('model').benign_fpr.mean().min():.2f}")
    mac("reproIshTreeFprMax", f"{t.groupby('model').benign_fpr.mean().max():.2f}")


def repro_ext():
    """R4-R5: akis duzeyi kisayollar ve guc 7 sinif / 4 grup (kod/14_repro_ext.py -> results/repro_ext/)."""
    c = pd.read_csv(R / "repro_ext" / "ci.csv").set_index("run")
    pr = pd.read_csv(R / "repro_ext" / "pairs.csv").set_index(["a", "b"])

    def p(run):
        return c.loc[run].macro_f1

    nice = {"behav": "Behavioural flow features", "+ports": "+ ports", "+ports+ip": "+ ports + IP octets",
            "+ports+ip+ts": "+ ports + IP + first-seen time"}
    rows = [f"{nice[fs]} & " + " & ".join(f3(p(f'R4_attack_{pt}_{fs}_LGBM')) for pt in ("rand", "temp", "chrono"))
            + " \\\\" for fs in nice]
    write("reproextnet", "\n".join(rows))
    rows = []
    for ls, nl in (("7class", "Seven classes"), ("4group", "Four groups (BAROP)")):
        for fs, nf in (("num+state", "samples"), ("num+state+roll5", "+ 5-sample rolling")):
            t = c.loc[f"R5_{ls}_temp_{fs}_LGBM"]
            rows.append(f"{nl if fs == 'num+state' else ''} & {nf} & " + " & ".join(
                f3(p(f"R5_{ls}_{pt}_{fs}_LGBM")) for pt in ("rand", "temp", "chrono")) + f" & {t.benign_fpr:.2f} \\\\")
    write("reproextpwr", "\n".join(rows))

    def d(a, b, m="LGBM"):
        r = pr.loc[(a.format(m=m), b.format(m=m))]
        return dci(r.delta, r.lo, r.hi)

    mac("extNetFlows", thousands(c.loc["R4_attack_rand_behav_LGBM"].n))
    mac("extNetBehavTemp", f3(p("R4_attack_temp_behav_LGBM")))
    mac("extNetBehavRand", f3(p("R4_attack_rand_behav_LGBM")))
    mac("extNetTsRand", f"{p('R4_attack_rand_+ports+ip+ts_LGBM'):.4f}")
    mac("extNetPortsRand", d("R4_attack_rand_+ports_{m}", "R4_attack_rand_behav_{m}"))
    mac("extNetPortsRandPt", f3(pr.loc[("R4_attack_rand_+ports_LGBM", "R4_attack_rand_behav_LGBM")].delta))
    mac("extNetPortsTemp", d("R4_attack_temp_+ports_{m}", "R4_attack_temp_behav_{m}"))
    mac("extNetPortsChrono", d("R4_attack_chrono_+ports_{m}", "R4_attack_chrono_behav_{m}"))
    mac("extNetTsTemp", d("R4_attack_temp_+ports+ip+ts_{m}", "R4_attack_temp_behav_{m}"))
    mac("extNetInflLGBM", d("R4_attack_rand_behav_{m}", "R4_attack_temp_behav_{m}"))
    mac("extNetInflXGB", d("R4_attack_rand_behav_{m}", "R4_attack_temp_behav_{m}", "XGB"))
    mac("extPwrPlainInfl", d("R5_7class_rand_num+state_{m}", "R5_7class_temp_num+state_{m}"))
    mac("extPwrRollInfl", d("R5_7class_rand_num+state+roll5_{m}", "R5_7class_temp_num+state+roll5_{m}"))
    mac("extPwrRollInflXGB", d("R5_7class_rand_num+state+roll5_{m}", "R5_7class_temp_num+state+roll5_{m}", "XGB"))
    mac("extPwrSevenTemp", f3(p("R5_7class_temp_num+state_LGBM")))
    mac("extPwrSevenRollTemp", f3(p("R5_7class_temp_num+state+roll5_LGBM")))
    mac("extPwrGroupRollTemp", f3(p("R5_4group_temp_num+state+roll5_LGBM")))
    mac("extPwrGroupRollRand", f3(p("R5_4group_rand_num+state+roll5_LGBM")))
    fpr = [c.loc[f"R5_{ls}_temp_{fs}_LGBM"].benign_fpr for ls in ("7class", "4group")
           for fs in ("num+state", "num+state+roll5")]
    mac("extPwrFprMin", f"{min(fpr):.2f}")
    mac("extPwrFprMax", f"{max(fpr):.2f}")
    pc = pd.read_csv(R / "repro_ext" / "perclass.csv")
    ss = pc[(pc["class"] == "syn-stealth") & pc.run.str.match(r"R5_7class_(temp|chrono)_.*_LGBM")].f1
    mac("extPwrStealthMin", f"{ss.min():.2f}")
    mac("extPwrStealthMax", f"{ss.max():.2f}")
    rc = pc[pc.run.isin(["R4_attack_rand_+ports_LGBM"]) & pc["class"].isin(
        ["aggressive-scan", "os-fingerprinting", "port-scan", "service-detection", "syn-stealth", "vuln-scan"])].f1
    mac("extNetReconPortsMin", f"{rc.min():.2f}")
    mac("extNetReconPortsMax", f"{rc.max():.2f}")


def method_m1():
    """M1: kayma-dayanikli egitim (DAFS, JTT) - base LGBM; tek tohum kosusu (kod/15_method_feas.py -> results/m1_seed1/).
    LGBM varsayilanlari deterministik: 5 tohumlu kosu (results/m1/) birebir ayni Delta'yi verdi."""
    p = pd.read_csv(R / "m1_seed1" / "pairs.csv")
    nice = {"chrono": "Chronological hold-out", "pmain": "P-main", "idle2charging": "Idle $\\to$ charging",
            "charging2idle": "Charging $\\to$ idle"}
    rows = []
    for ev, nm in nice.items():
        b = p[(p["eval"] == ev) & (p.a == "base")].iloc[0]
        cells = [ci(b.macro_f1, b.lo, b.hi)]
        for m in ("DAFS", "JTT"):
            r = p[(p["eval"] == ev) & (p.a == m)].iloc[0]
            cells.append(dci(r.delta, r.lo, r.hi))
        rows.append(f"{nm} & " + " & ".join(cells) + " \\\\")
    write("mone", "\n".join(rows))
    for ev, key in (("chrono", "Chrono"), ("pmain", "Pmain"), ("idle2charging", "IdleCh"), ("charging2idle", "ChIdle")):
        for m in ("DAFS", "JTT"):
            r = p[(p["eval"] == ev) & (p.a == m)].iloc[0]
            mac(f"mone{m.capitalize()}{key}", dci(r.delta, r.lo, r.hi))
    m = pd.read_csv(R / "m1_seed1" / "metrics.csv")
    d = m[m.method == "DAFS"]
    mac("moneDafsAucStart", f"{d.adv_auc_start.min():.2f}--{d.adv_auc_start.max():.2f}")
    mac("moneDafsKeptMin", str(int(d.n_feat.min())))
    mac("moneDafsKeptMax", str(int(d.n_feat.max())))


def method_m2():
    """M2: zamansal baglam + LightGBM (kod/16_m2_context.py). Tum varyantlar tek tohum (results/m2_s42/);
    B0 ve ABi2 icin 5 TCN tohumu (m2_s42, m2_s1..m2_s4). Delta = yontem - LGBM, eslesmis kume bootstrap."""
    seeds = {42: "m2_s42", 1: "m2_s1", 2: "m2_s2", 3: "m2_s3", 4: "m2_s4"}
    P = pd.concat([pd.read_csv(R / d / "pairs.csv").assign(seed=sd) for sd, d in seeds.items()])
    evs = {"pmain": "P-main", "chrono": "Chronological hold-out", "idle2charging": "Idle $\\to$ charging",
           "charging2idle": "Charging $\\to$ idle"}

    def agg(m, ev):
        q = P[(P.a == m) & (P["eval"] == ev)]
        assert len(q) == len(seeds), (m, ev, len(q))
        return q.delta.mean(), q.delta.min(), q.delta.max(), int((q.lo > 0).sum()), int((q.hi < 0).sum())

    rows = []
    for ev, nm in evs.items():
        b = P[(P.a == "base") & (P["eval"] == ev) & (P.seed == 42)].iloc[0]
        cells = [ci(b.macro_f1, b.lo, b.hi)]
        for m in ("B0", "ABi2"):
            mu, lo, hi, npos, nneg = agg(m, ev)
            cells.append(f"{mu:+.3f} [{lo:+.3f}, {hi:+.3f}] & {npos}/{nneg}")
        rows.append(f"{nm} & " + " & ".join(cells) + " \\\\")
    write("mtwo", "\n".join(rows))
    key = {"pmain": "Pmain", "chrono": "Chrono", "idle2charging": "IdleCh", "charging2idle": "ChIdle"}
    for m, mk in (("B0", "Bzero"), ("ABi2", "ABi")):
        for ev, ek in key.items():
            mu, lo, hi, npos, nneg = agg(m, ev)
            mac(f"mtwo{mk}{ek}", f"{mu:+.3f}")
            mac(f"mtwo{mk}{ek}Range", f"{lo:+.3f} to {hi:+.3f}")
            mac(f"mtwo{mk}{ek}Pos", str(npos))
            mac(f"mtwo{mk}{ek}Neg", str(nneg))
    s42 = P[P.seed == 42]
    for m, mk in (("A0", "Azero"), ("A2", "Atwo"), ("A4", "Afour"), ("Bi2", "Bi"), ("AB0", "ABzero")):
        r = s42[(s42.a == m) & (s42["eval"] == "pmain")].iloc[0]
        mac(f"mtwo{mk}PmainOne", dci(r.delta, r.lo, r.hi))
    # kesif taramalari F1 (P-main, pooled), tohum araligi
    rc = ["aggressive-scan", "os-fingerprinting", "port-scan", "service-detection", "syn-stealth", "vuln-scan"]
    rv = []
    for d in seeds.values():
        pc = pd.read_csv(R / d / "perclass.csv")
        rv.append(pc[(pc["eval"] == "pmain") & pc["class"].isin(rc)].groupby("method").f1.mean())
    rv = pd.DataFrame(rv)
    mac("mtwoReconBase", f3(rv["base"].iloc[0]))
    mac("mtwoReconABiMin", f3(rv["ABi2"].min()))
    mac("mtwoReconABiMax", f3(rv["ABi2"].max()))
    gates = [json.loads((R / d / "gate.json").read_text())["ABi2"]["passed"] for d in seeds.values()]
    mac("mtwoABiGatePass", str(sum(gates)))
    mac("mtwoSeeds", str(len(seeds)))


def main():
    repro()
    repro_ext()
    method_m1()
    method_m2()
    network_and_combined()
    data_numbers()
    alignment()
    benchmark()
    per_class()
    other_tasks()
    e4()
    e5()
    e6_e7()
    d_audit()
    cost()
    lines = ["% OTOMATIK URETILDI: kod/12_tables.py (results/ altindaki ciktilardan). Elle duzenlemeyin."]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(MAC.items())]
    (T / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    defs = ["% OTOMATIK URETILDI: kod/12_tables.py. Tablo govdeleri; main.tex'te \\tabinput{ad} ile kullanilir."]
    defs += [f"\\expandafter\\def\\csname tabbody@{k}\\endcsname{{%\n{v}%\n}}" for k, v in sorted(BODIES.items())]
    (T / "tabdefs.tex").write_text("\n".join(defs) + "\n", encoding="utf-8")
    print(len(MAC), "makro;", len(list(T.glob("*.tex"))), "tablo dosyasi")


if __name__ == "__main__":
    main()
