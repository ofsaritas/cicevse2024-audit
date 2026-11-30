"""Yayin paketi: kod + sonuc dosyalari (+ istege bagli turev veri) -> release/ klasoru ve zip, SHA-256 manifest.

Icerik:
  kod/        kod/*.py, kod/literatur/*.py, kod/run_*.cmd (kod/referans/ ve __pycache__ HARIC; referans baska bir
              projenin kodunun kopyasidir ve hicbir betik onu import etmez)
  results/    results/ altindaki tum CSV/JSON/MD ciktilari ve tahmin parquet'leri; *_smoke klasorleri ve
              results/hazirlik/*.parquet (CICEVSE2024'ten turetilmis veri) HARIC; results/literatur/ (yayinci
              sayfalari, tam metinler) telif nedeniyle HARIC
  derived/    --with-derived verilirse results/hazirlik/*.parquet. CIC lisansinin yeniden dagitima izin verdigi
              (atif sartiyla) yayindan once kullanici tarafindan dogrulanmalidir; varsayilan olarak dahil edilmez.
  README.md, LICENSE (MIT, yalnizca kod), CITATION.cff, requirements.txt, MANIFEST.sha256
Ham CICEVSE2024 dosyalari ASLA pakete girmez; README resmi indirme adresini verir.
Kullanim: python -I -X utf8 kod/18_build_release.py [--with-derived] [--version 1.0.0]
"""
import argparse
import hashlib
import shutil
import zipfile
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REL = ROOT / "release"

README = """# Auditing CICEVSE2024 — code and results (v{version})

Companion code for the manuscript *"Auditing CICEVSE2024: Undocumented Data Defects, Cross-Source Synchrony, and
Leakage-Controlled Evaluation for Electric Vehicle Charger Intrusion Detection"* (Ö. F. Sarıtaş, submitted to the International
Journal of Critical Infrastructure Protection).

## Contents
| Folder | Content |
|---|---|
| `kod/` | All scripts, numbered in execution order (see below). Comments are in Turkish (ASCII). |
| `logs/` | Empty; scripts write their logs here. |
| `results/` | Every result file used in the paper: metrics, pooled predictions (`preds/*.parquet`), cluster-bootstrap intervals, run information with script SHA-256 hashes. |
{derived_row}| `MANIFEST.sha256` | SHA-256 of every file in this package. |

The raw CICEVSE2024 files are **not** included. Download them from the Canadian Institute for Cybersecurity
(https://www.unb.ca/cic/datasets/evse-dataset-2024.html) and place them under `data/CICEVSE2024/` with the original folder names
(`Host Events/`, `Network Traffic/`, `Power Consumption/`). Cite the dataset as required by its licence.

## Reproducing
Python 3.11; versions in `requirements.txt`. Run every command from the package root:

```
python -I -X utf8 kod/01_veri_envanteri.py      # inventory of the raw files
python -I -X utf8 kod/02a_host_parse.py         # host windows (5 s)
python -I -X utf8 kod/02b_power_windows.py      # power samples
python -I -X utf8 kod/02c_net_flows.py          # EVSE-B flows
python -I -X utf8 kod/02d_align.py              # cross-source alignment
python -I -X utf8 kod/03_split.py               # tasks, P-main and P-random folds
python -I -X utf8 kod/04_tree.py                # E1-E3 tree models (then 99_fix_metrics_csv.py, 04b_summarize.py)
python -I -X utf8 kod/05_e4_e5.py               # charging state, fusion
python -I -X utf8 kod/06_audit_d.py             # defect effects D1-D5
python -I -X utf8 kod/07_e6_e7.py               # cross-session, ablations
python -I -X utf8 kod/09_dl.py                  # deep baselines (GPU)
python -I -X utf8 kod/08_cost.py                # latency and size
python -I -X utf8 kod/10_sensitivity_old.py     # without the suspect recording
python -I -X utf8 kod/11_stats.py               # cluster-bootstrap intervals
python -I -X utf8 kod/13_repro_lit.py --dl --epochs 10   # R1-R3 published set-ups
python -I -X utf8 kod/14_repro_ext.py           # R4-R5 shortcuts and rolling features
python -I -X utf8 kod/15_method_feas.py         # shift-robust training (negative result)
python -I -X utf8 kod/16_m2_context.py          # temporal context and delayed decisions (then --seed 1..4 --methods base B0 ABi2)
python -I -X utf8 kod/12_tables.py              # tables and number macros of the paper
python -I -X utf8 kod/17_figures.py             # figures
```
Every script also accepts `--smoke` (where applicable) for a fast check. Scripts write to `results/` and `logs/`.
Paths are resolved relative to the package root (the parent of `kod/`), so the package runs as unpacked once `data/`
is in place. Running `kod/12_tables.py` and `kod/17_figures.py` writes `tex/tables/` and `tex/figures/`.

## Licence
Code: MIT (see `LICENSE`). Result files: CC BY 4.0. The CICEVSE2024 data remain under the licence of their owners.
"""

CFF = """cff-version: 1.2.0
message: "If you use this software, please cite it as below."
title: "Auditing CICEVSE2024: code and results"
version: {version}
date-released: {today}
authors:
  - family-names: "Sarıtaş"
    given-names: "Ömer Faruk"
    orcid: "https://orcid.org/0000-0003-2383-3059"
    affiliation: "Department of Computer Engineering, Kayseri University"
license: MIT
"""

LICENSE = """MIT License

Copyright (c) {year} Ömer Faruk Sarıtaş

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
"""


def copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-derived", action="store_true")
    ap.add_argument("--version", default="1.0.0")
    a = ap.parse_args()
    if REL.exists():
        shutil.rmtree(REL)
    pkg = REL / f"cicevse2024-audit-v{a.version}"
    k = ROOT / "kod"
    for f in [*k.glob("*.py"), *k.glob("run_*.cmd"), *(k / "literatur").glob("*.py")]:
        copy(f, pkg / "kod" / f.relative_to(k))
    for f in (ROOT / "results").rglob("*"):
        rel = f.relative_to(ROOT / "results")
        if not f.is_file() or any(p.endswith("_smoke") for p in rel.parts):
            continue
        if rel.parts[0] == "literatur":      # yayinci sayfalari ve tam metin kopyalari: telif, paylasilmaz
            continue
        if rel.parts[0] == "hazirlik" and f.suffix == ".parquet":
            if a.with_derived:
                copy(f, pkg / "derived" / rel.name)
            continue
        copy(f, pkg / "results" / rel)
    copy(ROOT / "requirements.txt", pkg / "requirements.txt")
    (pkg / "logs").mkdir(parents=True, exist_ok=True)
    (pkg / "logs" / ".gitkeep").write_text("", encoding="utf-8")
    row = ("| `derived/` | Aligned derivative tables built from CICEVSE2024 (host windows, power samples, EVSE-B flows, "
           "splits). Redistributed under the dataset licence with attribution. |\n") if a.with_derived else ""
    (pkg / "README.md").write_text(README.format(version=a.version, derived_row=row), encoding="utf-8")
    (pkg / "CITATION.cff").write_text(CFF.format(version=a.version, today=date.today().isoformat()), encoding="utf-8")
    (pkg / "LICENSE").write_text(LICENSE.format(year=date.today().year), encoding="utf-8")
    files = sorted(p for p in pkg.rglob("*") if p.is_file())
    man = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(pkg).as_posix()}" for p in files]
    (pkg / "MANIFEST.sha256").write_text("\n".join(man) + "\n", encoding="utf-8")
    z = REL / f"{pkg.name}.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(pkg.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(REL).as_posix())
    print(f"{len(files) + 1} dosya; {z.name} {z.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
