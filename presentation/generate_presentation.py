"""Build the final-project presentation (12 slides, 600 s) with python-pptx.

Usage (from the repository root):
    python presentation/generate_presentation.py            # writes presentation/Final_Project_Presentation.pptx
    python presentation/generate_presentation.py --check    # also cross-checks numbers against data/processed/

Outputs (all in presentation/):
    Final_Project_Presentation.pptx   editable deck, native shapes/charts/tables, speaker notes on every slide
    Speaker_Script.md                 the spoken script, with per-slide timing (generated from SCRIPT below)
    figures/                          the project figures the deck embeds (copied from docs/figures/)

Every number on the slides comes from a measured result in this repository:
  nuclear-data pipeline : docs/experiments_report.md, docs/bigdata_architecture.md, notebooks/02-10 outputs
  fusion PINN           : docs/fusion_pinn_report.md, data/processed/pinn/** (runs/*/comparison.json,
                          bench/results.csv, ablation/*/final_*.csv)
The PINN values below are a snapshot of those files; --check re-reads them when data/processed/pinn exists.

Requires python-pptx (pinned in docker/requirements.txt) and Pillow.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData, XyChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION, XL_MARKER_STYLE
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml import parse_xml
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "presentation"
FIG_DIR = OUT_DIR / "figures"
PPTX = OUT_DIR / "Final_Project_Presentation.pptx"
SCRIPT_MD = OUT_DIR / "Speaker_Script.md"

# ----------------------------------------------------------------------------------------------
# Palette: dark navy, white, cyan (+ one muted red, used only for failures / limitations)
NAVY = RGBColor(0x0B, 0x1F, 0x3A)
NAVY2 = RGBColor(0x16, 0x32, 0x5C)
CYAN = RGBColor(0x00, 0xA6, 0xC8)
CYAN_D = RGBColor(0x00, 0x7C, 0x99)   # cyan dark enough for text on white
ICE = RGBColor(0xE6, 0xF6, 0xFA)      # light cyan card fill
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
INK = RGBColor(0x1A, 0x22, 0x33)
GREY = RGBColor(0x5A, 0x6B, 0x7D)
LINE = RGBColor(0xC5, 0xD3, 0xDE)
RED = RGBColor(0xC2, 0x41, 0x4B)
FONT = "Calibri"

# ----------------------------------------------------------------------------------------------
# Measured numbers used in native charts (sources in comments; --check verifies the PINN ones)
LIBRARY_UQ = {  # docs/experiments_report.md §9.2, notebooks/06_library_uq.ipynb
    "PCA k=64\n(all curves)": 92.4,
    "PCA k=64\n(held-out curves)": 92.2,
    "AE k=8\n(held-out split)": 28.8,
}
ROWS_PER_T = {"0 K": 75.2, "293.6 K": 21.0, "600 K": 19.4, "900 K": 18.4, "1200 K": 17.7}  # §12.1, M rows
PINN_REL_L2 = {  # data/processed/pinn/runs/{main,extrap_t05}/comparison.json, grid_rel_l2
    "main": {"baseline": 9.980339091271162e-04, "pinn": 6.473826215369627e-05},
    "extrap_t05": {"baseline": 0.47979679703712463, "pinn": 4.925474422634579e-05},
}
BENCH_RESIDUAL = {  # data/processed/pinn/bench/results.csv, suite=size, residual=True
    "serial, 1 thread": {"compute": [0.042, 0.246, 2.495, 39.634]},
    "serial, 10 threads": {"compute": [0.014, 0.121, 1.369, 12.878]},
    "Spark local[*]": {"compute": [0.486, 0.512, 3.694, 15.815], "e2e": [8.12, 7.77, 9.71, 23.08]},
}
BENCH_N = [1e4, 1e5, 1e6, 1e7]

FIGURES = [  # (file in docs/figures, what it shows)
    ("endf_vs_point2025_curves.png", "U-235 fission and U-238 capture: ENDF MF=3 vs POINT2025"),
    ("scale_spark.png", "stage-1 ETL strong scaling and throughput"),
    ("endf_vs_point2025_compressors.png", "held-out reconstruction error vs k, PCA vs AE"),
    ("rrr_linear_u238.png", "U-238 capture reconstructions in the resonance region"),
    ("pinn_fields_extrap_t05.png", "PINN vs data-only fields, labels only for t <= 0.5"),
    ("mf33_paired.png", "paired MC: latent-space vs full-space delta k"),
]

# ----------------------------------------------------------------------------------------------
# Speaker script: (title, seconds, spoken text, presenter cue). Notes and Speaker_Script.md come from it.
SCRIPT = [
    ("Title", 15,
     "Good afternoon. We are Dharun Ramesh and Seho Kim. Our project asks one question: can a compressed, "
     "distributed representation of nuclear data carry its uncertainty all the way to reactor safety quantities?",
     "Open on the question; do not read the title."),
    ("Motivation and problem statement", 45,
     "Every reactor calculation starts from cross sections: the probability that a neutron of a given energy causes "
     "fission, capture or scattering in a nucleus. They set the multiplication factor, the power and the feedback that "
     "keeps a reactor stable. Our proposal framed the engineer's question: if the data are off by half a percent at "
     "one energy, how much does the safety margin move? The difficulty is that every energy point is an uncertain "
     "input. On our shared grid that is thirty-five million dimensions, and one dense covariance for a single curve has "
     "four hundred million entries. One-at-a-time sensitivity runs and dense matrix factorisations do not scale to that.",
     "Transition: so what do these data actually look like?"),
    ("Dataset: from sparse ENDF to dense POINT2025", 60,
     "Our data is ENDF/B-VIII.1, the U.S. evaluated nuclear data library: 558 materials, four reactions each, so 1,758 "
     "curves. Cross sections span twelve decades of energy and jump by three to four orders of magnitude in the "
     "resonance region. A key part of the project is Seho's POINT2025 study. Seho found that the raw ENDF file keeps "
     "only a smooth background there, the orange line, because resonances are stored as parameters: uranium-235 "
     "fission is exactly zero below 2.2 keV. Seho moved the pipeline to POINT2025, the pointwise reconstruction of "
     "the same evaluation, in blue: thirty-nine times more points, and a meaningful k-infinity of 1.005 instead of "
     "0.664. Sampling a grid aliases narrow resonances; exact bin averages keep the integrals within 0.02 percent. "
     "Spark absorbed the growth: the ETL went from 35 to 50 seconds.",
     "Credit Seho by name; point at the resonance band, then at the table."),
    ("The Big Data challenge", 40,
     "On the left is the theoretical scale. One curve, U-238 capture at zero kelvin, has 1.79 million points; the "
     "library on one common grid is 35 million dimensions; one dense covariance needs 3.2 gigabytes. In the middle "
     "is what we processed with Seho's five-temperature run: 2,790 files and 4.9 gigabytes of text, turned into 152 "
     "million rows. All of it ran on one 10-core, 12-gigabyte machine, so distribution mattered for memory as much "
     "as for speed.",
     "Stress: theoretical vs processed scale are different numbers."),
    ("End-to-end system architecture", 60,
     "Here is the pipeline we actually built. Solid boxes are implemented and measured; dashed boxes were proposed but "
     "not done. Spark parses every evaluated file in parallel and writes a long Parquet table, optionally on HDFS. A "
     "second Spark job resamples each curve onto one 20,000-point energy grid, which gives a wide table with one array "
     "per curve. We compress it with PCA on the driver and an autoencoder sweep on Ray. Spark then runs the Monte "
     "Carlo, the library-wide test and the sensitivity studies. The middle row is a separate track, a physics-informed "
     "network for a heat equation that reuses the same Spark and PyTorch stack but never touches the nuclear data. The "
     "dashed row is what we did not do: a multi-node cluster, distributed data-parallel training and a transport solver.",
     "Trace the arrows once from left to right."),
    ("Distributed storage and Spark ETL", 45,
     "Why these tools? The work is parallel over files, so stage one runs one Spark task per file, and each task emits "
     "one record per curve with arrays that Spark explodes on the JVM side. Parquet gives a typed, columnar table that "
     "every later stage re-reads, partitioned by nuclide. HDFS ran as a single node in Docker, with identical Monte "
     "Carlo results on HDFS and local disk. Fifty-three POINT2025 files crashed the parser until Seho skipped a section "
     "we never use. The result: 152 million rows in 556 seconds, and 4.4 times faster on 8 cores before file-size "
     "skew flattens the curve.",
     "Point at the plateau in the scaling plot."),
    ("Deep dimensionality reduction", 55,
     "Each curve is a 20,000-dimensional vector of log cross sections. PCA is the linear autoencoder: the encoder "
     "projects onto the top k principal directions and the decoder maps back. Our deep alternative is a masked MLP "
     "autoencoder trained on Ray, whose loss separates where sigma is zero from how large it is. We measure the loss of "
     "information on held-out curves, with relative L2 error and with the flux-weighted average that the reactor sees. "
     "On the dense data PCA wins: held-out error 0.24 against 0.33, and under a second instead of 36 minutes. Sixty-four "
     "components is a 312-fold compression. Seho's dense-data experiments exposed the catch in the lower plot: a "
     "log-space model returns a geometric mean, so U-238 capture drops from 6.94 to 0.9 barns. The fixes were to "
     "anchor the Monte Carlo on the original curves, and to store the exact resonance-window mean.",
     "Transition: compression is one half; the other half is physics-informed learning."),
    ("Physics-informed neural network", 65,
     "Our second track is a separate proof of concept: a normalised one-dimensional plasma heat equation, not the "
     "cross-section data. A conventional network fits labelled points only. A physics-informed network also penalises "
     "the equation itself: the residual T-t minus chi T-x-x minus S, at twenty thousand unlabelled collocation points, "
     "plus the initial and boundary conditions. The network is a small four-by-sixty-four tanh MLP from x and t to "
     "temperature. Automatic differentiation gives exact derivatives of the network output; we differentiate twice "
     "through the graph, so no finite-difference grid is needed. We chose a manufactured solution, e to the minus t "
     "times sine pi x, so the error is known everywhere. In the figure, labels stop at t equals one half: the data-only "
     "network collapses in the upper half, while the PINN stays on the true field.",
     "Say clearly: separate PDE, not ENDF."),
    ("Uncertainty quantification and Monte Carlo", 55,
     "How do we propagate uncertainty? The evaluators publish covariance matrices for cross sections and neutron "
     "multiplicity. We draw log-normal multipliers that reproduce exactly those covariances, perturb the curves, pass "
     "them through the encoder and decoder, and evaluate the reactor quantity for every sample. Spark runs one task per "
     "batch, and each batch is seeded by its id, so the answer does not depend on partitioning. Every method uses the "
     "same draws, so the scatter plot compares each latent result with the full-space result sample by sample. Two "
     "caveats: our early synthetic kernel was only a test signal, and the reactor model is a homogenised proxy, not a "
     "transport calculation. The covariances are physical; the figure of merit is simplified.",
     "Blue points on the diagonal = latent space works."),
    ("Experimental results", 75,
     "These are our three main results. On the left, the project claim tested on the whole library: for 1,682 uncertain "
     "quantities, does propagation through 64 latent dimensions match propagation through 20,000? PCA reproduces 92.4 "
     "percent, and 92.2 percent on curves it never saw; the autoencoder reproduces 29 percent. Over five seeds and "
     "splits PCA stays at 92.1 plus or minus 0.3. So deep compression is a negative result here: a linear latent space "
     "is enough. In the middle, the PINN against the identical data-only network: fifteen times more accurate with "
     "labels everywhere, and when labels stop halfway the data-only error is 48 percent while the PINN's is five in a "
     "hundred thousand. On the right, safety quantities: k-infinity moves by about 500 pcm, but the Doppler and void "
     "coefficients move by only 0.8 and 2.1 percent, because their states share the same data errors.",
     "Slow down here; this is the key slide."),
    ("Scalability and limitations", 55,
     "Does it scale? We report only what we measured. For PINN inference, multi-threaded PyTorch on one machine beats "
     "Spark at every size up to ten million points. Spark pays about seven seconds to start; it overtakes "
     "single-threaded code only at ten million points, and inference scales 2.7 times on 8 cores. The ETL reached 4.4 "
     "times. Everything ran in Spark local mode on one machine, with a single-node HDFS: no multi-node measurements. "
     "Memory, not CPU, was the real limit. Scientifically, the reactor numbers come from proxy models, and the PINN "
     "is an educational surrogate with unconverged ablation runs.",
     "Be explicit: no speed-up is claimed beyond the measured ones."),
    ("Conclusion and future work", 30,
     "To conclude: we built a reproducible Spark pipeline from raw evaluated files to uncertainty on safety "
     "coefficients on Seho's dense POINT2025 data, showed that a 64-dimensional linear latent space carries 92 percent "
     "of the library's uncertainty while the deep autoencoder does not, and showed that physics constraints let a "
     "network extrapolate. Next: a real "
     "cluster, a transport solver and compressing resonance shapes. Thank you; we are happy to take questions.",
     "End on the repository link."),
]

SOURCES = [  # small reference line per slide
    "",
    "Sources: project proposal (2026); docs/experiments_report.md §9.3, docs/bigdata_architecture.md (M1).",
    "POINT2025 dense-data study: Seho Kim (feat/point2025, PR #4). Sources: NNDC; docs/experiments_report.md §2; docs/endf_vs_point2025.md.",
    "Sources: docs/experiments_report.md §9.3 and §12.1; docs/bigdata_architecture.md §2.",
    "Sources: src/heisenbig/{etl,grid,compress,autoencoder,uq,covariance,library_uq}.py; src/heisenbig/pinn/.",
    "Sources: docs/bigdata_architecture.md §2–3; docs/experiments_report.md §12.1 (293.6 K, 558 files, 21 M rows).",
    "Dense-data compression, bias and window experiments: Seho Kim (PR #4, #5). Sources: docs/experiments_report.md §3–6.",
    "Sources: docs/fusion_pinn_report.md; data/processed/pinn/ablation/extrap_t05 (seed 0, Spark-evaluated 201×101 grid).",
    "Sources: src/heisenbig/covariance.py; docs/experiments_report.md §7 (2,000 paired samples, POINT2025).",
    "Sources: experiments_report.md §9.2, §10, §13.2; data/processed/pinn/runs/*/comparison.json (seed 0, 3,000 epochs).",
    "Sources: data/processed/pinn/bench/results.csv (10-vCPU Docker VM); docs/bigdata_architecture.md §2–3.",
    "",
]


# ----------------------------------------------------------------------------------------------
# helpers
def _run_fmt(run, size=None, bold=None, color=None, italic=None):
    f = run.font
    f.name = FONT
    if size is not None:
        f.size = Pt(size)
    if bold is not None:
        f.bold = bold
    if italic is not None:
        f.italic = italic
    if color is not None:
        f.color.rgb = color


def _bullet(p, char="•", indent=0.24):
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", str(int(Emu(Inches(indent)))))
    pPr.set("indent", str(-int(Emu(Inches(indent)))))
    pPr.append(pPr.makeelement(qn("a:buFont"), {"typeface": "Arial"}))
    pPr.append(pPr.makeelement(qn("a:buChar"), {"char": char}))


def text(slide, x, y, w, h, paras, size=16, color=INK, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, space=6, name=None):
    """paras: list of str | (str, dict). dict keys: size, bold, color, italic, bullet, align, runs."""
    shp = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        shp.name = name
    tf = shp.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    for i, item in enumerate(paras):
        s, o = (item, {}) if isinstance(item, str) else item
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = o.get("align", align)
        p.space_after = Pt(o.get("space", space))
        runs = o.get("runs") or [(s, {})]
        for rs, ro in runs:
            r = p.add_run()
            r.text = rs
            _run_fmt(r, ro.get("size", o.get("size", size)), ro.get("bold", o.get("bold", bold)),
                     ro.get("color", o.get("color", color)), ro.get("italic", o.get("italic")))
        if o.get("bullet"):
            _bullet(p)
    return shp


def box(slide, x, y, w, h, label, fill=ICE, line=CYAN, dash=False, size=13, color=INK, bold=False,
        shape=MSO_SHAPE.ROUNDED_RECTANGLE, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, name=None, lw=1.25):
    shp = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        shp.name = name
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        shp.adjustments[0] = 0.10
    if fill is None:
        shp.fill.background()
    else:
        shp.fill.solid()
        shp.fill.fore_color.rgb = fill
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line
        shp.line.width = Pt(lw)
        if dash:
            shp.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    _no_style(shp)
    tf = shp.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.08)
    tf.margin_top = tf.margin_bottom = Inches(0.04)
    tf.vertical_anchor = anchor
    lines = label if isinstance(label, list) else [label]
    for i, item in enumerate(lines):
        s, o = (item, {}) if isinstance(item, str) else item
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = o.get("align", align)
        r = p.add_run()
        r.text = s
        _run_fmt(r, o.get("size", size), o.get("bold", bold), o.get("color", color), o.get("italic"))
    return shp


def _no_style(shp):
    """Drop the theme style reference so shapes get no theme shadow or effects (fill/line are explicit)."""
    st = shp._element.find(qn("p:style"))
    if st is not None:
        shp._element.remove(st)


def arrow(slide, x1, y1, x2, y2, color=CYAN_D, width=1.75, dash=False):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = color
    c.line.width = Pt(width)
    if dash:
        c.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    ln = c.line._get_or_add_ln()
    ln.append(ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"}))
    return c


def picture(slide, path, x, y, max_w, max_h, name=None, align="center"):
    with Image.open(path) as im:
        pw, ph = im.size
    w = max_w
    h = w * ph / pw
    if h > max_h:
        h = max_h
        w = h * pw / ph
    dx = (max_w - w) / 2 if align == "center" else 0
    pic = slide.shapes.add_picture(str(path), Inches(x + dx), Inches(y), Inches(w), Inches(h))
    pic.name = name or path.stem
    return pic, (x + dx, y, w, h)


def stat(slide, x, y, w, big, small, color=CYAN_D, big_size=30, small_size=14):
    text(slide, x, y, w, 0.6, [big], size=big_size, bold=True, color=color)
    text(slide, x, y + 0.62, w, 0.75, [small], size=small_size, color=INK)


def title(slide, s, dark=False):
    t = slide.shapes.title
    t.left, t.top, t.width, t.height = Inches(0.6), Inches(0.3), Inches(12.1), Inches(0.8)
    tf = t.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.text = s
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    _run_fmt(p.runs[0], 30, True, WHITE if dark else NAVY)


def footer(slide, n, source, dark=False):
    if source:
        text(slide, 0.6, 7.02, 11.0, 0.3, [(source, {"italic": True})], size=10,
             color=(LINE if dark else GREY), name="Source")
    shp = slide.shapes.add_textbox(Inches(12.15), Inches(7.0), Inches(0.6), Inches(0.3))
    shp.name = "Slide number"
    tf = shp.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.RIGHT
    col = "C5D3DE" if dark else "5A6B7D"
    p._p.append(parse_xml(
        f'<a:fld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        f'id="{{B6F15528-21DE-4FAA-801E-634DDDAF4B2{n % 10}}}" type="slidenum">'
        f'<a:rPr lang="en-US" sz="1100"><a:solidFill><a:srgbClr val="{col}"/></a:solidFill>'
        f'<a:latin typeface="{FONT}"/></a:rPr><a:t>{n}</a:t></a:fld>'))


def notes(slide, idx):
    t, secs, spoken, cue = SCRIPT[idx]
    slide.notes_slide.notes_text_frame.text = (
        f"[{secs} s] {t}\n\n{spoken}\n\nCue: {cue}\n\n{SOURCES[idx] or 'Sources: see Speaker_Script.md.'}")


def log_axis(axis, lo=None, hi=None):
    sc = axis._element.find(qn("c:scaling"))
    sc.insert(0, sc.makeelement(qn("c:logBase"), {"val": "10"}))
    if lo is not None:
        axis.minimum_scale = lo
    if hi is not None:
        axis.maximum_scale = hi


def style_chart(ch, title_text=None, size=12):
    ch.font.name = FONT
    ch.font.size = Pt(size)
    ch.font.color.rgb = INK
    if title_text:
        ch.has_title = True
        ch.chart_title.text_frame.text = title_text
        r = ch.chart_title.text_frame.paragraphs[0].runs[0]
        _run_fmt(r, 14, True, NAVY)
    else:
        ch.has_title = False


def bg(slide, color):
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = color


# ----------------------------------------------------------------------------------------------
def build():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for f, _ in FIGURES:
        src = ROOT / "docs" / "figures" / f
        if not src.exists():
            sys.exit(f"missing figure {src}")
        shutil.copy2(src, FIG_DIR / f)
    fig = lambda f: FIG_DIR / f  # noqa: E731

    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    prs.core_properties.title = "Higher Dimensionality Uncertainty Quantification in Nuclear Reactor Physics"
    prs.core_properties.author = "Dharun Ramesh, Seho Kim"
    prs.core_properties.subject = "NYU Tandon CS-GY 6513 Big Data, Fall 2026 - final project"
    LAYOUT = prs.slide_layouts[5]  # Title Only: real title placeholders (outline view, accessibility)
    slides = []

    def new(dark=False):
        s = prs.slides.add_slide(LAYOUT)
        bg(s, NAVY if dark else WHITE)
        slides.append(s)
        return s

    # 1 ── Title ---------------------------------------------------------------------------------
    s = new(dark=True)
    t = s.shapes.title
    t.left, t.top, t.width, t.height = Inches(0.8), Inches(1.5), Inches(11.7), Inches(1.9)
    tf = t.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.BOTTOM
    tf.text = "Higher Dimensionality Uncertainty Quantification in Nuclear Reactor Physics"
    tf.paragraphs[0].alignment = PP_ALIGN.LEFT
    _run_fmt(tf.paragraphs[0].runs[0], 40, True, WHITE)
    text(s, 0.8, 3.65, 11.7, 0.9,
         ["Objective: compress the ENDF/B-VIII.1 cross-section library with distributed Big Data tools, and test whether "
          "uncertainty propagated through the compressed space matches full-space propagation."],
         size=20, color=CYAN)
    text(s, 0.8, 4.95, 11.7, 1.4, [
        ("Dharun Ramesh (dr4075@nyu.edu)   ·   Seho Kim (sk13811@nyu.edu)", {"size": 18, "color": WHITE}),
        ("NYU Tandon School of Engineering — CS-GY 6513 Big Data, Fall 2026", {"size": 16, "color": LINE}),
    ])
    for i, lab in enumerate(["Spark", "Parquet / HDFS", "PyTorch · Ray", "Monte-Carlo UQ", "PINN"]):
        box(s, 0.8 + i * 2.05, 6.35, 1.85, 0.42, lab, fill=NAVY2, line=CYAN, size=13, color=WHITE)
    footer(s, 1, "", dark=True)
    notes(s, 0)

    # 2 ── Motivation ----------------------------------------------------------------------------
    s = new()
    title(s, "Motivation: millions of uncertain inputs behind one safety margin")
    q = box(s, 0.6, 1.4, 4.6, 3.1, [
        ("“If our cross-section data is off by 0.5 % at a certain energy level, how much will that change our "
         "safety margins?”", {"size": 20, "italic": True, "color": NAVY, "align": PP_ALIGN.LEFT}),
        ("— the engineer's question from our proposal", {"size": 13, "color": GREY, "align": PP_ALIGN.LEFT}),
    ], fill=ICE, line=None, anchor=MSO_ANCHOR.MIDDLE)
    q.text_frame.margin_left = q.text_frame.margin_right = Inches(0.3)
    text(s, 0.6, 4.85, 4.6, 1.9, [
        ("Scientific motivation", {"bold": True, "color": NAVY, "size": 16}),
        ("Reactor design and licensing need margins with honest error bars.", {"bullet": True, "size": 15}),
        ("Computational motivation", {"bold": True, "color": NAVY, "size": 16}),
        ("Treating each energy point as an input explodes the dimension.", {"bullet": True, "size": 15}),
    ], space=4)
    rows = [
        ("1", "Cross sections drive every reactor quantity",
         "σ(E) = probability that a neutron of energy E causes fission, capture or scattering. "
         "It sets k, power and feedback coefficients."),
        ("2", "Every energy point is an uncertain input",
         "1,758 curves × 20,000 grid energies = 35 M dimensions. A dense covariance of one curve: "
         "20,000² = 4 × 10⁸ entries (3.2 GB)."),
        ("3", "Conventional approaches do not scale",
         "One model run per perturbed input; dense N×N factorisations (infeasible at N = 20,000); "
         "coarse energy groups that average away resonances."),
    ]
    for i, (n, h, d) in enumerate(rows):
        y = 1.4 + i * 1.8
        c = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(5.65), Inches(y + 0.05), Inches(0.55), Inches(0.55))
        c.fill.solid()
        c.fill.fore_color.rgb = CYAN
        c.line.fill.background()
        _no_style(c)
        c.text_frame.text = n
        _run_fmt(c.text_frame.paragraphs[0].runs[0], 18, True, WHITE)
        c.text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
        text(s, 6.45, y, 6.3, 0.45, [h], size=18, bold=True, color=NAVY)
        text(s, 6.45, y + 0.5, 6.3, 1.1, [d], size=15, color=INK)
    footer(s, 2, SOURCES[1])
    notes(s, 1)

    # 3 ── Dataset + POINT2025 study ---------------------------------------------------------------
    s = new()
    title(s, "The dataset: from sparse ENDF to dense POINT2025")
    picture(s, fig("endf_vs_point2025_curves.png"), 0.6, 1.3, 7.5, 2.6, name="Cross-section plot")
    text(s, 0.6, 3.85, 7.5, 0.35,
         ["Orange: raw ENDF MF=3. Blue: POINT2025, resonances reconstructed and broadened (293.6 K)."],
         size=12, color=GREY)
    text(s, 0.6, 4.3, 7.5, 1.3, [
        ("σ(E), in barns (10⁻²⁴ cm²): the effective target area of a nucleus for one reaction; MT 1, 2, 18, 102.",
         {"bullet": True}),
        ("Raw ENDF keeps resonances as parameters (MF=2): U-235 fission in MF=3 is exactly 0 below 2.24 keV.",
         {"bullet": True}),
    ], size=14, space=5)
    box(s, 0.6, 5.45, 7.5, 1.1, [
        ("Bin averages, not point samples", {"bold": True, "color": NAVY, "size": 14, "align": PP_ALIGN.LEFT}),
        ("U-238 capture one-group error vs a 400 k-point reference: +4.4 % with point sampling at N = 2,000; "
         "≤ 0.02 % with exact bin averages at every N.", {"size": 13, "align": PP_ALIGN.LEFT}),
    ], fill=ICE, line=None, anchor=MSO_ANCHOR.MIDDLE)
    rows = [("558 materials, 1,758 curves", "ENDF MF=3", "POINT2025"),
            ("points (rows)", "0.54 M", "21.0 M (39×)"),
            ("max points per curve", "41,080", "273,142"),
            ("exact zeros on grid", "49.5 %", "0.1 %"),
            ("grid", "2,000 values", "20,000 bin averages"),
            ("Spark ETL time", "35 s", "50 s"),
            ("k∞ (dilute proxy)", "0.664", "1.005"),
            ("temperatures", "0 K", "0 – 1200 K (5)")]
    tbl = s.shapes.add_table(len(rows), 3, Inches(8.35), Inches(1.3), Inches(4.4), Inches(0.42 * len(rows))).table
    tbl.columns[0].width, tbl.columns[1].width, tbl.columns[2].width = Inches(1.75), Inches(1.1), Inches(1.55)
    for r, row in enumerate(rows):
        for c, val in enumerate(row):
            cell = tbl.cell(r, c)
            cell.fill.solid()
            cell.fill.fore_color.rgb = NAVY if r == 0 else (ICE if c == 2 else WHITE)
            cell.margin_left = cell.margin_right = Inches(0.06)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            tf.text = val
            _run_fmt(tf.paragraphs[0].runs[0], 12 if r == 0 else 13, r == 0 or c == 2, WHITE if r == 0 else INK)
    text(s, 8.35, 1.45 + 0.42 * len(rows), 4.4, 0.9, [
        ("POINT2025 study by Seho Kim: dense-data ETL, bin-average gridding, ENDF vs POINT2025 comparison.",
         {"size": 13, "color": CYAN_D, "bold": True})])
    footer(s, 3, SOURCES[2])
    notes(s, 2)

    # 4 ── Big Data challenge -------------------------------------------------------------------
    s = new()
    title(s, "The Big Data challenge: theoretical vs processed scale")
    box(s, 0.6, 1.4, 4.0, 3.9, "", fill=WHITE, line=LINE, name="Theoretical card")
    text(s, 0.85, 1.55, 3.6, 0.45, ["Theoretical scale"], size=19, bold=True, color=NAVY)
    text(s, 0.85, 2.05, 3.6, 3.9, [
        ("1.79 M points in one curve (U-238 capture, 0 K)", {"bullet": True}),
        ("35.2 M dimensions: 1,758 curves × 20,000 energies", {"bullet": True}),
        ("4 × 10⁸ covariance entries for one 20,000-point curve: 3.2 GB, eigendecomposition takes hours",
         {"bullet": True}),
        ("“Millions of dimensions” (proposal) when every point is an independent input", {"bullet": True}),
    ], size=15, space=8)
    box(s, 4.85, 1.4, 4.0, 3.9, "", fill=ICE, line=None, name="Processed card")
    text(s, 5.1, 1.55, 3.6, 0.45, ["Processed in this project"], size=19, bold=True, color=NAVY)
    text(s, 5.1, 2.05, 3.6, 3.9, [
        ("2,790 files, 4.93 GB of ENDF text", {"bullet": True}),
        ("151.8 M long rows → 2.99 GB Parquet", {"bullet": True}),
        ("8,790 curves × 20,000 bin averages → 1.41 GB wide table", {"bullet": True}),
        ("One machine: Docker VM, 10 vCPU, ~12 GB RAM, Spark local mode", {"bullet": True}),
    ], size=15, space=8)
    cd = CategoryChartData()
    cd.categories = list(ROWS_PER_T)
    cd.add_series("Rows (millions)", list(ROWS_PER_T.values()))
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(9.1), Inches(1.4), Inches(3.65), Inches(3.9), cd)
    gf.name = "Rows per temperature chart"
    ch = gf.chart
    style_chart(ch, "Long rows per temperature (M)")
    ch.has_legend = False
    pl = ch.plots[0]
    pl.gap_width = 55
    pl.has_data_labels = True
    pl.data_labels.number_format = "0.0"
    pl.data_labels.number_format_is_linked = False
    pl.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    pl.data_labels.font.size = Pt(12)
    ser = pl.series[0]
    ser.format.fill.solid()
    ser.format.fill.fore_color.rgb = CYAN
    ser.points[0].format.fill.solid()
    ser.points[0].format.fill.fore_color.rgb = NAVY
    va = ch.value_axis
    va.has_major_gridlines = False
    va.visible = False
    va.maximum_scale = 90
    ch.category_axis.tick_labels.font.size = Pt(11)
    ch.category_axis.format.line.color.rgb = LINE
    text(s, 0.6, 5.65, 12.1, 0.9, [
        ("Why distributed: ", {"runs": [("Why distributed: ", {"bold": True, "color": NAVY}),
                                         ("the work is parallel over files, curves, nuclides and Monte-Carlo samples, and "
                                          "several temperature slices no longer fit next to the Spark JVM in one driver.", {})]}),
    ], size=17)
    footer(s, 4, SOURCES[3])
    notes(s, 3)

    # 5 ── Architecture -------------------------------------------------------------------------
    s = new()
    title(s, "End-to-end system architecture (as implemented)")
    W, H = 2.75, 0.95
    xs = [0.6, 3.72, 6.84, 9.96]
    A = [("ENDF/B-VIII.1 + POINT2025", "2,790 text files"),
         ("PySpark ETL", "1 task per file → arrays per curve"),
         ("Parquet  xs_long", "partitioned by nuclide · HDFS optional"),
         ("Spark resampling → xs_wide", "20,000-pt grid · 1 array per curve")]
    for x, (a, b) in zip(xs, A):
        box(s, x, 1.35, W, H, [(a, {"bold": True, "size": 14, "color": NAVY}), (b, {"size": 12, "color": INK})])
    for i in range(3):
        arrow(s, xs[i] + W, 1.35 + H / 2, xs[i + 1], 1.35 + H / 2)
    B = [(9.96, "Compression", "PCA k=64 (driver) · AE sweep (Ray)"),
         (6.84, "Spark Monte Carlo UQ", "MF=33/31 prior · paired · seeded per batch"),
         (3.72, "Final analysis", "k∞ · α_D · α_V · library UQ · sensitivities")]
    for x, a, b in B:
        box(s, x, 2.75, W, H, [(a, {"bold": True, "size": 14, "color": NAVY}), (b, {"size": 12, "color": INK})])
    arrow(s, xs[3] + W / 2, 1.35 + H, xs[3] + W / 2, 2.75)
    arrow(s, 9.96, 2.75 + H / 2, 6.84 + W, 2.75 + H / 2)
    arrow(s, 6.84, 2.75 + H / 2, 3.72 + W, 2.75 + H / 2)
    box(s, 0.6, 2.75, W, H, [("Report & notebooks", {"bold": True, "size": 14, "color": NAVY}),
                             ("01–10 · figures · JSON summaries", {"size": 12})], fill=WHITE, line=CYAN)
    arrow(s, 3.72, 2.75 + H / 2, 0.6 + W, 2.75 + H / 2)
    # PINN side track
    box(s, 0.6, 4.15, 12.1, 1.3, "", fill=None, line=NAVY, lw=1.0, name="PINN track frame")
    text(s, 0.8, 4.22, 3.3, 1.15, [
        ("Side track: fusion PINN", {"bold": True, "color": NAVY, "size": 15}),
        ("separate 1-D heat-equation proof of concept; does not use ENDF data", {"size": 12, "color": GREY}),
    ], space=2)
    P = [("Spark point generation", "Parquet train / val / eval"),
         ("PyTorch PINN training", "data-only vs PINN · 18-run ablation"),
         ("Spark inference", "mapInPandas · model cached per worker")]
    for i, (a, b) in enumerate(P):
        x = 4.2 + i * 2.85
        box(s, x, 4.32, 2.5, 0.95, [(a, {"bold": True, "size": 13, "color": NAVY}), (b, {"size": 11})])
        if i:
            arrow(s, x - 0.35, 4.32 + 0.475, x, 4.32 + 0.475)
    # proposed (dashed)
    text(s, 0.6, 5.65, 2.4, 0.9, [("Proposed, not implemented", {"bold": True, "color": RED, "size": 14})],
         anchor=MSO_ANCHOR.MIDDLE)
    for i, lab in enumerate(["Multi-node Spark / HDFS cluster", "Distributed data-parallel (DDP) training",
                             "Transport-code figure of merit (OpenMC)"]):
        box(s, 3.0 + i * 3.25, 5.7, 3.0, 0.8, lab, fill=WHITE, line=GREY, dash=True, size=13, color=GREY)
    text(s, 0.6, 6.62, 12.1, 0.3, [("Solid outline: implemented and measured.   Dashed outline: proposed only.",
                                    {"size": 12, "color": GREY})])
    footer(s, 5, SOURCES[4])
    notes(s, 4)

    # 6 ── Storage + ETL ------------------------------------------------------------------------
    s = new()
    title(s, "Distributed storage and Spark ETL")
    picture(s, fig("scale_spark.png"), 0.6, 1.35, 6.6, 2.4, name="ETL scaling plot")
    stat(s, 0.6, 4.05, 3.2, "151.8 M rows", "in 556 s (stage 1, all 5 temperatures)")
    stat(s, 3.95, 4.05, 3.2, "4.37×", "speed-up on 8 cores (156 s → 36 s); skew plateau at 4.4×")
    text(s, 0.6, 5.55, 6.6, 1.3, [
        ("Fixed on the way: ", {"runs": [("Fixed on the way: ", {"bold": True, "color": NAVY}),
                                          ("Parquet reader batch 4,096 → 256 rows (650 MB per task OOM); driver holds "
                                           "one temperature slice at a time.", {})]}),
    ], size=14)
    items = [
        ("HDFS", "single-node NameNode + DataNode in Docker; MC results identical on HDFS and local FS"),
        ("Parquet", "columnar, typed schema (za, mt, T, E, σ, interp law, idx); σ vectors as array<double>"),
        ("Partitioning", "xs_long by nuclide; one task per file (ETL), per nuclide (library UQ), per MC batch"),
        ("Spark transforms", "file → arrays per curve → posexplode on the JVM; groupBy(nuclide, MT, T) + "
                             "applyInPandas resampling"),
        ("Cleaning", "MF=2 dropped (53 files crashed the parser) → 558/558 parse; errors logged, not fatal; "
                     "non-PSD covariances rejected"),
    ]
    for i, (h, d) in enumerate(items):
        y = 1.35 + i * 1.08
        box(s, 7.55, y, 1.75, 0.9, h, fill=NAVY, line=None, size=14, color=WHITE, bold=True)
        text(s, 9.45, y, 3.3, 0.95, [d], size=13, anchor=MSO_ANCHOR.MIDDLE)
    footer(s, 6, SOURCES[5])
    notes(s, 5)

    # 7 ── Dimensionality reduction ---------------------------------------------------------------
    s = new()
    title(s, "Dimensionality reduction: linear PCA vs a deep autoencoder")
    picture(s, fig("endf_vs_point2025_compressors.png"), 0.6, 1.3, 6.9, 2.45, name="Reconstruction error vs k")
    picture(s, fig("rrr_linear_u238.png"), 0.6, 3.95, 6.9, 2.25, name="U-238 reconstruction plot")
    text(s, 0.6, 6.3, 6.9, 0.6, [("Bottom: U-238 capture, original (black) vs log-PCA reconstruction (blue) and two "
                                  "resonance-window variants. Smooth reconstructions lose resonance peaks.",
                                  {"size": 12, "color": GREY})])
    box(s, 7.85, 1.3, 4.9, 1.55, [
        ("PCA = linear encoder / decoder", {"bold": True, "color": NAVY, "size": 15, "align": PP_ALIGN.LEFT}),
        ("z = Vₖᵀ (log₁₀σ − μ)      σ̂ = 10^(μ + Vₖ z)", {"size": 15, "align": PP_ALIGN.LEFT}),
        ("AE: 2N → 512 → 256 → k → 256 → 512 → 2N; loss = BCE(zero mask) + MSE(log σ)",
         {"size": 13, "align": PP_ALIGN.LEFT}),
    ], fill=ICE, line=None, anchor=MSO_ANCHOR.MIDDLE)
    stat(s, 7.85, 3.1, 2.35, "312×", "20,000 → 64 numbers per curve")
    stat(s, 10.4, 3.1, 2.35, "0.24 vs 0.33", "held-out median rel. L2, PCA vs AE (k = 32)")
    stat(s, 7.85, 4.65, 2.35, "< 1 s", "PCA fit vs 36 min Ray AE sweep (41 M params)")
    stat(s, 10.4, 4.65, 2.35, "6.94 → 0.9 b", "U-238 ⟨σc⟩ after log-space reconstruction", color=RED)
    text(s, 7.85, 6.05, 4.9, 0.85, [("Fixes (Seho's POINT2025 study): anchored latent MC (mean within 3e-4); exact "
                                     "window mean → k∞ 0.997 vs 1.005 at k = 64.", {"size": 13})])
    footer(s, 7, SOURCES[6])
    notes(s, 6)

    # 8 ── PINN --------------------------------------------------------------------------------
    s = new()
    title(s, "Physics-informed neural network (separate proof of concept)")
    box(s, 0.6, 1.25, 12.1, 0.5, "Separate PDE: normalised 1-D plasma heat transport with a manufactured exact solution. "
        "It does not model ENDF cross sections.", fill=ICE, line=None, size=14, color=NAVY, bold=True)
    box(s, 0.6, 1.95, 5.8, 1.15, [
        ("∂T/∂t = χ ∂²T/∂x² + S(x, t),   x, t ∈ [0, 1],  χ = 0.1", {"size": 16, "bold": True, "color": NAVY}),
        ("T(x,0) = sin πx,   T(0,t) = T(1,t) = 0,   T* = e^(−t) sin πx", {"size": 14}),
    ], fill=WHITE, line=CYAN)
    # network diagram
    labels = ["(x, t)", "64", "64", "64", "64", "T(x, t)"]
    for i, lab in enumerate(labels):
        x = 0.6 + i * 0.99
        sh = MSO_SHAPE.OVAL if i in (0, 5) else MSO_SHAPE.ROUNDED_RECTANGLE
        box(s, x, 3.3, 0.8, 0.75, lab, fill=(NAVY if i in (0, 5) else CYAN), line=None, size=12, color=WHITE,
            bold=True, shape=sh)
        if i:
            arrow(s, x - 0.19, 3.675, x, 3.675, width=1.25)
    text(s, 0.6, 4.1, 5.8, 0.3, [("4 hidden layers × 64, tanh, Xavier init — 12.7 k parameters",
                                  {"size": 12, "color": GREY})])
    text(s, 0.6, 4.5, 5.8, 2.4, [
        ("Conventional NN: ", {"runs": [("Conventional NN: ", {"bold": True, "color": NAVY}),
                                         ("minimise L_data on 256 labelled points only.", {})]}),
        ("PINN loss: ", {"runs": [("PINN loss: ", {"bold": True, "color": NAVY}),
                                   ("L = λ_pde‖r‖² + λ_ic‖T(x,0) − sin πx‖² + λ_bc‖T(0|1, t)‖² + λ_data‖T − T_obs‖²", {})]}),
        ("Residual: ", {"runs": [("Residual: ", {"bold": True, "color": NAVY}),
                                  ("r = T_t − χ T_xx − S at 20,000 unlabelled collocation points.", {})]}),
        ("Autodiff: ", {"runs": [("Autodiff: ", {"bold": True, "color": NAVY}),
                                  ("T_t, T_xx from torch.autograd (create_graph = True): exact, no mesh.", {})]}),
    ], size=14, space=6)
    picture(s, fig("pinn_fields_extrap_t05.png"), 6.65, 1.95, 6.1, 4.3, name="PINN fields plot")
    text(s, 6.65, 4.75, 6.1, 1.0, [
        ("Labels only for t ≤ 0.5. Top: ground truth, data-only, PINN (λ_pde = 0.1, 1). Bottom: residual RMS vs t and "
         "|T − T*| (log scale).", {"size": 12, "color": GREY})])
    stat(s, 6.65, 5.6, 2.9, "0.48 → 4.9e-5", "grid rel. L2: data-only vs PINN when labels stop at t = 0.5")
    stat(s, 9.75, 5.6, 2.9, "15×", "lower rel. L2 with labels everywhere (1.0e-3 → 6.5e-5)")
    footer(s, 8, SOURCES[7])
    notes(s, 7)

    # 9 ── UQ -------------------------------------------------------------------------------------
    s = new()
    title(s, "Uncertainty quantification: Spark Monte Carlo in the latent space")
    steps = [("ENDF covariances", "MF=33 σ, MF=31 ν̄ · 1,763 groups"),
             ("Log-normal draws", "ln m ~ N(−diag Σ/2, Σ),  E[m]=1, Cov = C"),
             ("Perturb → encode → decode", "anchored: σ₀ · g(z₀+δ)/g(z₀)"),
             ("Evaluate QoI per sample", "k∞, α_D, α_V, 3-group σ"),
             ("Spark tasks", "1 per batch · seed = (seed, method, batch)")]
    for i, (a, b) in enumerate(steps):
        y = 1.35 + i * 1.0
        box(s, 0.6, y, 4.3, 0.8, [(a, {"bold": True, "size": 14, "color": NAVY}), (b, {"size": 12})])
        if i:
            arrow(s, 2.75, y - 0.2, 2.75, y)
    picture(s, fig("mf33_paired.png"), 5.25, 1.35, 7.5, 3.1, name="Paired MC scatter")
    stat(s, 5.25, 4.6, 2.4, "±0.752 %", "k∞ uncertainty: MC = first-order sandwich")
    stat(s, 7.8, 4.6, 2.4, "0.94 / 1.00", "PCA latent vs full Δk: corr / slope")
    stat(s, 10.35, 4.6, 2.4, "0.37", "AE latent corr (std 2.5× too large)", color=RED)
    box(s, 0.6, 6.4, 12.1, 0.5, "Statistical assumption: log-normal sampling of evaluated covariances (the earlier "
        "synthetic 0.75 % kernel was only a test signal). Not validated: the k∞ proxy (homogenised, infinite medium, "
        "analytic flux).", fill=ICE, line=None, size=12, color=INK, align=PP_ALIGN.LEFT)
    footer(s, 9, SOURCES[8])
    notes(s, 8)

    # 10 ── Results ------------------------------------------------------------------------------
    s = new()
    title(s, "Experimental results: three measured findings")
    # (a) library UQ
    cd = CategoryChartData()
    cd.categories = list(LIBRARY_UQ)
    cd.add_series("QoIs reproduced (%)", list(LIBRARY_UQ.values()))
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.6), Inches(1.3), Inches(4.1), Inches(3.9), cd)
    gf.name = "Library UQ chart"
    ch = gf.chart
    style_chart(ch, "① Library UQ: 1,682 QoIs reproduced (%)")
    ch.has_legend = False
    pl = ch.plots[0]
    pl.gap_width = 50
    pl.has_data_labels = True
    pl.data_labels.number_format = '0.0"%"'
    pl.data_labels.number_format_is_linked = False
    pl.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    pl.data_labels.font.size = Pt(14)
    pl.data_labels.font.bold = True
    ser = pl.series[0]
    for i, c in enumerate([CYAN, CYAN, RED]):
        pt = ser.points[i]
        pt.format.fill.solid()
        pt.format.fill.fore_color.rgb = c
    va = ch.value_axis
    va.minimum_scale, va.maximum_scale = 0, 110
    va.visible = False
    va.has_major_gridlines = False
    ch.category_axis.tick_labels.font.size = Pt(11)
    ch.category_axis.format.line.color.rgb = LINE
    text(s, 0.6, 5.3, 4.1, 1.5, [
        ("312× compression; reproduced = corr ≥ 0.9 and std within ±10 % of full-space MC.", {"bullet": True}),
        ("5 seeds/splits: PCA 92.1 ± 0.3 %, AE 29.5 ± 0.6 %.", {"bullet": True}),
    ], size=13, space=4)
    # (b) PINN vs NN
    cd = CategoryChartData()
    cd.categories = ["Labels everywhere", "Labels only t ≤ 0.5"]
    cd.add_series("Data-only NN", [PINN_REL_L2["main"]["baseline"], PINN_REL_L2["extrap_t05"]["baseline"]])
    cd.add_series("PINN", [PINN_REL_L2["main"]["pinn"], PINN_REL_L2["extrap_t05"]["pinn"]])
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(4.95), Inches(1.3), Inches(4.1), Inches(3.9), cd)
    gf.name = "PINN vs NN chart"
    ch = gf.chart
    style_chart(ch, "② Grid relative L2 error (log scale)")
    ch.has_legend = True
    ch.legend.position = XL_LEGEND_POSITION.BOTTOM
    ch.legend.include_in_layout = False
    ch.legend.font.size = Pt(12)
    pl = ch.plots[0]
    pl.gap_width = 60
    pl.overlap = -10
    for ser, c in zip(pl.series, [GREY, CYAN]):
        ser.format.fill.solid()
        ser.format.fill.fore_color.rgb = c
    va = ch.value_axis
    log_axis(va, 1e-5, 10)
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = LINE
    va.tick_labels.font.size = Pt(11)
    va.tick_labels.number_format = "0E+0"
    va.tick_labels.number_format_is_linked = False
    ch.category_axis.tick_labels.font.size = Pt(12)
    text(s, 4.95, 5.3, 4.1, 1.5, [
        ("Rel. L2: 1.0e-3 → 6.5e-5 (labels everywhere); 0.48 → 4.9e-5 (t ≤ 0.5). Residual RMS 2.0e-2 → 3.4e-4.",
         {"bullet": True}),
        ("Ablation, 3 seeds, matched epoch 1650: PINN 6–7× more accurate; no PINN run converged.",
         {"bullet": True}),
    ], size=13, space=4)
    # (c) safety coefficients
    text(s, 9.35, 1.3, 3.4, 0.4, ["③ Safety quantities (MF=33/31)"], size=14, bold=True, color=NAVY)
    stat(s, 9.35, 1.8, 3.4, "±507 pcm", "k∞ = 1.384 (0.51 %), balance FOM")
    stat(s, 9.35, 3.05, 3.4, "−2.70 ± 0.022", "Doppler α_D, pcm/K (0.8 %)")
    stat(s, 9.35, 4.3, 3.4, "−62.2 ± 1.3", "void α_V, pcm/%void (2.1 %)")
    text(s, 9.35, 5.55, 3.4, 1.3, [
        ("States correlate at 0.9994–0.9999, so data errors cancel.", {"bullet": True}),
        ("PCA latent: std ratio 1.00–1.01.", {"bullet": True}),
    ], size=13, space=4)
    footer(s, 10, SOURCES[9])
    notes(s, 9)

    # 11 ── Scalability --------------------------------------------------------------------------
    s = new()
    title(s, "Scalability and limitations")
    cd = XyChartData()
    styles = [("serial, 1 thread", "compute", RGBColor(0x5B, 0x6B, 0x8C), False, "Serial, 1 thread"),
              ("serial, 10 threads", "compute", NAVY, False, "Serial, 10 threads"),
              ("Spark local[*]", "compute", CYAN, False, "Spark, warm job"),
              ("Spark local[*]", "e2e", CYAN, True, "Spark, incl. start-up")]
    for key, kind, _, _, name in styles:
        ser = cd.add_series(name)
        for n, v in zip(BENCH_N, BENCH_RESIDUAL[key][kind]):
            ser.add_data_point(n, v)
    gf = s.shapes.add_chart(XL_CHART_TYPE.XY_SCATTER_LINES, Inches(0.6), Inches(1.3), Inches(6.6), Inches(5.0), cd)
    gf.name = "Runtime vs size chart"
    ch = gf.chart
    style_chart(ch, "PINN inference + autograd residual: runtime (s) vs points")
    ch.has_legend = True
    ch.legend.position = XL_LEGEND_POSITION.BOTTOM
    ch.legend.include_in_layout = False
    ch.legend.font.size = Pt(12)
    for ser, (_, _, col, dash, _) in zip(ch.plots[0].series, styles):
        ser.smooth = False
        ser.format.line.color.rgb = col
        ser.format.line.width = Pt(2.25)
        if dash:
            ser.format.line.dash_style = MSO_LINE_DASH_STYLE.DASH
        ser.marker.style = XL_MARKER_STYLE.CIRCLE
        ser.marker.size = 7
        ser.marker.format.fill.solid()
        ser.marker.format.fill.fore_color.rgb = col
        ser.marker.format.line.color.rgb = col
    xa, ya = ch.category_axis, ch.value_axis
    log_axis(xa, 1e4, 1e7)
    log_axis(ya, 0.01, 100)
    for ax, t_ in ((xa, "evaluation points"), (ya, "seconds")):
        ax.has_title = True
        ax.axis_title.text_frame.text = t_
        _run_fmt(ax.axis_title.text_frame.paragraphs[0].runs[0], 12, False, GREY)
        ax.tick_labels.font.size = Pt(11)
        ax.tick_labels.number_format = "0E+0" if ax is xa else "General"
        ax.tick_labels.number_format_is_linked = False
        ax.has_major_gridlines = True
        ax.major_gridlines.format.line.color.rgb = LINE
    stat(s, 7.55, 1.3, 2.5, "~7 s", "Spark cold overhead: session, scan, worker start")
    stat(s, 10.25, 1.3, 2.5, "12.9 vs 15.8 s", "10 M points: 10-thread PyTorch vs Spark (warm)")
    stat(s, 7.55, 2.75, 2.5, "2.7×", "Spark inference on 8 cores (1 M pts)")
    stat(s, 10.25, 2.75, 2.5, "4.37×", "Spark ETL on 8 cores; file skew plateau")
    text(s, 7.55, 4.2, 5.2, 0.4, ["Limitations"], size=16, bold=True, color=RED)
    text(s, 7.55, 4.6, 5.2, 2.3, [
        ("Spark local mode on one 10-vCPU, 12 GB VM; single-node HDFS: no multi-node measurement.", {"bullet": True}),
        ("Memory was the limit: 4 OOM failures, each fixed (batch size, concurrency caps).", {"bullet": True}),
        ("k∞, α_D, α_V from proxy models (homogenised cell, analytic flux); no transport solve.", {"bullet": True}),
        ("PINN: educational 1-D PDE; 3 seeds; ablation runs budget-stopped, unconverged.", {"bullet": True}),
    ], size=13, space=4)
    footer(s, 11, SOURCES[10])
    notes(s, 10)

    # 12 ── Conclusion ---------------------------------------------------------------------------
    s = new(dark=True)
    title(s, "Conclusion and future work", dark=True)
    cols = [("Contributions", [
        "Spark pipeline on Seho's dense POINT2025 data: 2,790 files → 152 M rows → UQ of safety coefficients",
        "A 64-dim PCA latent space carries 92\u00a0% of the library's evaluated uncertainty; the deep AE 29\u00a0%",
        "PINN: physics loss gives 15× accuracy and correct extrapolation"]),
        ("Remaining limitations", [
            "Single machine; proxy reactor models",
            "Latent space smears resonance shapes (Doppler, energy-resolved sensitivities)",
            "PINN is an educational surrogate"]),
        ("Future work", [
            "Multi-node cluster run, one task per curve",
            "Transport-code figure of merit (OpenMC)",
            "Shape-preserving compression of resonances"])]
    for i, (h, items) in enumerate(cols):
        x = 0.6 + i * 4.1
        box(s, x, 1.45, 3.85, 3.9, "", fill=NAVY2, line=None)
        text(s, x + 0.25, 1.6, 3.4, 0.45, [h], size=19, bold=True, color=CYAN)
        text(s, x + 0.25, 2.15, 3.4, 3.1, [(t_, {"bullet": True}) for t_ in items], size=16, color=WHITE, space=10)
    text(s, 0.6, 5.75, 12.1, 0.5, [("Repository: https://github.com/dr1810/HeisenBig", {"size": 16, "color": CYAN})])
    footer(s, 12, "", dark=True)
    notes(s, 11)

    prs.save(PPTX)
    return prs


def write_script_md():
    total = sum(t for _, t, _, _ in SCRIPT)
    words = sum(len(s.split()) for _, _, s, _ in SCRIPT)
    out = ["# Final presentation — speaker script", "",
           "Higher Dimensionality Uncertainty Quantification in Nuclear Reactor Physics — Dharun Ramesh, Seho Kim  ",
           "NYU Tandon CS-GY 6513 Big Data, Fall 2026", "",
           f"Deck: `presentation/Final_Project_Presentation.pptx` · {len(SCRIPT)} slides · "
           f"{total} s total · {words} spoken words (≈ {words / (total / 60):.0f} words per minute).", "",
           "Generated by `presentation/generate_presentation.py` from the same text as the speaker notes.", "",
           "**Credit.** The dense POINT2025 work is by Seho Kim: reading POINT2025, bin-average gridding, the "
           "ENDF vs POINT2025 comparison, the Jensen-bias, anchoring and resonance-window experiments, and the "
           "five-temperature scale-up (feat/point2025, feat/rrr-linear, feat/scale-up). Slides 3, 4, 6, 7 and 12 credit it.", "",
           "**Demonstrated vs proposed.** Everything in this script was implemented and measured in the repository, "
           "except where it says *proposed* or *future work*: multi-node cluster runs, distributed data-parallel "
           "training and a transport-code figure of merit were not done.", "",
           "| # | Slide | Time | Cumulative |", "|---|---|---|---|"]
    cum = 0
    for i, (t, secs, _, _) in enumerate(SCRIPT, 1):
        cum += secs
        out.append(f"| {i} | {t} | {secs} s | {cum // 60}:{cum % 60:02d} |")
    out.append("")
    for i, (t, secs, spoken, cue) in enumerate(SCRIPT, 1):
        out += [f"## Slide {i} — {t} ({secs} s)", "", spoken, "", f"*Cue:* {cue}", ""]
        if SOURCES[i - 1]:
            out += [f"*{SOURCES[i - 1]}*", ""]
    SCRIPT_MD.write_text("\n".join(out))
    return total, words


def check():
    """Re-read the PINN outputs (git-ignored) and compare with the snapshot used for the charts."""
    pinn = ROOT / "data" / "processed" / "pinn"
    if not pinn.exists():
        print("check: data/processed/pinn not found; skipped (snapshot values used)")
        return True
    ok = True
    for run, vals in PINN_REL_L2.items():
        d = json.loads((pinn / "runs" / run / "comparison.json").read_text())
        for k, v in vals.items():
            got = d[k]["grid_rel_l2"]
            ok &= abs(got - v) <= 1e-9 * max(1, abs(v))
            print(f"check: {run}/{k} grid_rel_l2 {got:.6g} (deck {v:.6g})")
    rows = [r for r in csv.DictReader((pinn / "bench" / "results.csv").open())
            if r["suite"] == "size" and r["residual"] == "True"]
    for key, kinds in BENCH_RESIDUAL.items():
        for kind, vals in kinds.items():
            col = "compute_s" if kind == "compute" else "e2e_s"
            got = [float(r[col]) for r in sorted((r for r in rows if r["label"] == key), key=lambda r: int(r["n"]))]
            good = all(abs(g - v) < 0.006 for g, v in zip(got, vals)) and len(got) == len(vals)
            ok &= good
            print(f"check: bench {key} {kind}: {'ok' if good else 'MISMATCH'} {[round(g, 3) for g in got]}")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="cross-check numbers against data/processed/pinn")
    a = ap.parse_args()
    build()
    total, words = write_script_md()
    print(f"wrote {PPTX.relative_to(ROOT)} and {SCRIPT_MD.relative_to(ROOT)}: {len(SCRIPT)} slides, {total} s, "
          f"{words} words")
    if total != 600:
        sys.exit(f"timing is {total} s, not 600 s")
    if a.check and not check():
        sys.exit("numbers do not match the experiment outputs")
