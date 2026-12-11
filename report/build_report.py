"""Builds the project report (Word .docx) from the figures in ../figures.

Run it from anywhere:   python report/build_report.py
Needs two libraries:    pip install python-docx matplotlib
  python-docx writes Word files: Document() makes an empty one, add_paragraph()/add_table() fill it.
  matplotlib draws the schematic (Figure 1); every other figure is a PNG the project scripts saved.

Format follows the BIOE 5800 project brief: R21-style, under 6 pages, US Letter, 0.5 inch margins,
Arial 11, single spacing, two to three aims, each with what success and non-success look like
and how a non-success would be handled, plus a deep-learning "decision box" as the backend.
To change the text, edit the strings below and run the script again.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                       # draw straight to a file; no window needed
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

HERE = Path(__file__).resolve().parent      # .../report
FIG = HERE.parent / "figures"               # PNGs written by the MATLAB and Python scripts
BENCH = HERE.parent / "ai" / "results3d" / "bench_summary.csv"   # written by ai/bench3d.py


def read_bench():
    """Accuracy rows of bench_summary.csv as {model name: {metric: value}}; the speed section is skipped."""
    import csv
    lines = BENCH.read_text().split("\n\n")[0].splitlines()
    return {r["model"]: {k: float(v) for k, v in r.items() if k != "model"} for r in csv.DictReader(lines)}
OUT = HERE / "TFUS_beamforming_example_report.docx"
BLUE = RGBColor(0x1F, 0x4E, 0x79)


# ---------------------------------------------------------------- Figure 1
def draw_block_diagram(path):
    """Schematic of the project. Colours group the three aims; the purple box is the decision box."""
    fig, ax = plt.subplots(figsize=(12, 3.4))
    ax.set_xlim(0, 12); ax.set_ylim(0, 3.4); ax.axis("off")

    def box(x, y, w, h, text, color, bold=False, lw=1.0):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.08",
                                    facecolor=color, edgecolor="#333333", linewidth=lw))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.8,
                fontweight="bold" if bold else "normal")

    def arrow(x1, y1, x2, y2, text=None):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color="#333333", lw=1.2))
        if text:
            ax.text((x1 + x2) / 2 + 0.05, (y1 + y2) / 2, text, fontsize=7, style="italic", color="#333333")

    a1, a2, a3, grey = "#DCE9F5", "#E8DDF2", "#DDEFD9", "#EEEEEE"
    # Aim 1: physics model (top row)
    ax.text(1.9, 3.22, "Aim 1: linear delay-and-sum model of the skull (MATLAB)", fontsize=9.5, fontweight="bold", color="#1F4E79")
    box(0.05, 2.15, 1.55, 0.85, "Inputs\nskull CT or mesh,\npose, target", grey)
    box(1.9, 2.15, 1.75, 0.85, "Skull rays\nbone plate formula:\ntime shift, loss", a1)
    box(3.95, 2.15, 1.65, 0.85, "Focusing law\n256 firing delays\n(delay-and-sum)", a1)
    box(5.9, 2.15, 1.65, 0.85, "Superposition\np = E w\n3D field", a1)
    box(7.85, 2.15, 1.65, 0.85, "z-plane checks\nnulls, grating lobes,\nclock rounding", a1)
    for x1, x2 in ((1.6, 1.9), (3.65, 3.95), (5.6, 5.9), (7.55, 7.85)):
        arrow(x1, 2.575, x2, 2.575)
    # Aim 3: live view (top right)
    box(9.85, 2.15, 2.1, 0.85, "Aim 3: 3D Slicer\nlive field, sliders;\noperator's new pose\ngoes back to Inputs", a3)
    # Aim 2: the decision box (bottom row)
    ax.text(0.05, 1.42, "Aim 2: deep-learning decision box (PyTorch)", fontsize=9.5, fontweight="bold", color="#5B2C83")
    box(0.05, 0.2, 1.95, 0.95, "Training data\nTFUScapes: 2,483 k-Wave\nsims, 125 skulls", grey)
    box(2.2, 0.2, 2.4, 0.95, "3D U-Net (1.4 M weights)\nin: CT + transducer +\nlinear-model field\nout: correction to the field", a2)
    box(5.0, 0.2, 2.6, 0.95, "Decision rule (5-network ensemble)\nfocus within 2 mm of target?\npeak in the brain, not the bone?\nnetworks agree within 2 mm?", a2, lw=1.8)
    box(8.0, 0.6, 1.7, 0.55, "GO: treat", "#CDEBC5")
    box(8.0, 0.0, 1.7, 0.5, "RE-AIM, or\nrun k-Wave", "#F6D5C8")
    arrow(2.0, 0.675, 2.2, 0.675)
    arrow(4.6, 0.675, 5.0, 0.675)
    arrow(7.6, 0.8, 8.0, 0.85); arrow(7.6, 0.55, 8.0, 0.25)
    arrow(6.7, 2.15, 3.8, 1.15)
    ax.text(5.35, 1.78, "physics prior", fontsize=7, style="italic", color="#333333")
    arrow(9.7, 0.875, 10.6, 2.15, "shown live")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- Word helpers
def shade(cell, hex_fill):
    """Background colour of a table cell (python-docx has no direct method, so add the XML tag)."""
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), hex_fill)
    tc_pr.append(shd)


def fix_widths(t, widths):
    """Column widths in inches. Word reads the cell widths, LibreOffice the table grid, so set both."""
    t.autofit = False
    for j, w in enumerate(widths):
        t.columns[j].width = Inches(w)
        for cell in t.columns[j].cells:
            cell.width = Inches(w)


def para(doc, text="", size=None, bold=False, italic=False, color=None, align=None, before=0, after=3, lead=None):
    """One paragraph. 'lead' is an optional bold opening phrase, as in 'Rationale. ...'."""
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(before)
    p.paragraph_format.space_after = Pt(after)
    if align is not None:
        p.alignment = align
    pieces = ([(lead + " ", True)] if lead else []) + [(text, bold)]
    for piece, is_bold in pieces:
        r = p.add_run(piece)
        r.bold = is_bold; r.italic = italic
        if size: r.font.size = Pt(size)
        if color is not None: r.font.color.rgb = color
    return p


def h1(doc, text):
    para(doc, text, size=11, bold=True, color=BLUE, before=5, after=2).paragraph_format.keep_with_next = True


def h2(doc, text):
    para(doc, text, bold=True, before=3, after=1).paragraph_format.keep_with_next = True


def body(doc, text, lead=None):
    para(doc, text, align=WD_ALIGN_PARAGRAPH.JUSTIFY, lead=lead)


def figure(doc, image, caption_title, caption, width=7.5):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(1)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(image), width=Inches(width))
    para(doc, caption, size=8.5, align=WD_ALIGN_PARAGRAPH.JUSTIFY, after=4, lead=caption_title).runs[0].font.size = Pt(8.5)


def table(doc, rows, widths, header_fill="1F4E79", band_fill="F2F6FA", size=9):
    """rows[0] is the header row. Widths are in inches and should add up to 7.5."""
    t = doc.add_table(rows=len(rows), cols=len(widths))
    t.style = "Table Grid"
    for i, row in enumerate(rows):
        for j, text in enumerate(row):
            cell = t.cell(i, j)
            cell.width = Inches(widths[j])
            cell.text = ""
            run = cell.paragraphs[0].add_run(text)
            run.font.size = Pt(size)
            if i == 0:
                run.bold = True
                run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
                shade(cell, header_fill)
            elif i % 2 == 0:
                shade(cell, band_fill)
    fix_widths(t, widths)
    for row in t.rows[:-1]:                     # keep the table on one page (no header left alone)
        for cell in row.cells:
            for par in cell.paragraphs:
                par.paragraph_format.keep_with_next = True
    doc.add_paragraph().paragraph_format.space_after = Pt(0)
    return t


def boxed(doc, lead, text, fill="DCE9F5"):
    t = doc.add_table(rows=1, cols=1)
    t.style = "Table Grid"
    cell = t.cell(0, 0); cell.width = Inches(7.5); shade(cell, fill)
    p = cell.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.add_run(lead + " ").bold = True
    p.add_run(text)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


def page_number_footer(section):
    """Centred page number. Word fills in the number from a PAGE field."""
    p = section.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    for kind, text in (("begin", None), (None, "PAGE"), ("end", None)):
        if kind:
            el = OxmlElement("w:fldChar"); el.set(qn("w:fldCharType"), kind)
        else:
            el = OxmlElement("w:instrText"); el.text = text
        run._r.append(el)


# ---------------------------------------------------------------- the report
def outcome(doc, success, failure, mitigation):
    """The brief asks, per aim, what success and non-success look like and how a failure is handled."""
    t = doc.add_table(rows=3, cols=2)
    t.style = "Table Grid"
    for i, (name, text, fill) in enumerate((("Success looks like", success, "E2F0D9"),
                                           ("Non-success looks like", failure, "FBE5D6"),
                                           ("Mitigation", mitigation, "F2F2F2"))):
        a, b = t.cell(i, 0), t.cell(i, 1)
        a.width, b.width = Inches(1.45), Inches(6.05)
        for cell, txt, bold in ((a, name, True), (b, text, False)):
            cell.text = ""
            r = cell.paragraphs[0].add_run(txt); r.font.size = Pt(9.5); r.bold = bold
            shade(cell, fill)
    fix_widths(t, (1.45, 6.05))
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


def build():
    HERE.mkdir(exist_ok=True)
    fig1 = HERE / "fig1_block_diagram.png"
    draw_block_diagram(fig1)

    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Inches(8.5), Inches(11)
    sec.top_margin = sec.bottom_margin = sec.left_margin = sec.right_margin = Inches(0.5)
    doc.styles["Normal"].font.name = "Arial"
    doc.styles["Normal"].font.size = Pt(11)
    doc.styles["Normal"].paragraph_format.line_spacing = 1.0          # single spacing, as the brief asks
    page_number_footer(sec)

    para(doc, "Focusing Ultrasound Through the Skull: A Delay-and-Sum Model, a Physics-Guided "
              "Deep-Learning Decision Box and Live Guidance in 3D Slicer",
         size=13, bold=True, color=BLUE, align=WD_ALIGN_PARAGRAPH.CENTER, after=1.5)
    para(doc, "BIOE 5800 Signals and Systems for Biomedical Engineers, Northeastern University. R21-style "
              "project report. Team: Parthiv Myreddy, [add teammate names]. All results are from simulation; "
              "nothing here is a measurement.",
         size=9, italic=True, align=WD_ALIGN_PARAGRAPH.CENTER, after=2)

    # The section order follows the course's example R21 report (Canvas: BIOE5800_Example_R21_Whale_...):
    # Specific Aims -> Background and Significance -> Innovation -> Approach -> Discussion.
    # ---- 1. Specific aims (introduction and hypothesis)
    h1(doc, "1. SPECIFIC AIMS (Introduction and Hypothesis)")
    body(doc, "Transcranial focused ultrasound (tFUS) concentrates sound on a spot a few millimetres wide deep "
              "in the brain without surgery. It is used to ablate tissue for tremor, to open the blood-brain "
              "barrier for drug delivery and, at low intensity, to modulate neural activity, and more than 50 "
              "clinical trials are under way [10]. The skull gets in the way: it moves the focus by millimetres "
              "and takes much of its pressure [1,2].")
    body(doc, "Full-wave solvers such as k-Wave [8] predict this well but take minutes to hours per run; "
              "networks trained on their output are fast but opaque (Sec. 2). We propose to close this gap by coupling a linear "
              "delay-and-sum model, built from the tools of this course, to a 3D network trained on k-Wave that "
              "learns only the correction to it, and to a decision rule that knows when to hand the case back "
              "to the solver (Fig. 1).")
    boxed(doc, "Central hypothesis.",
          "A linear delay-and-sum model captures how the skull moves and weakens the focus, and a network given "
          "that model as an input predicts the k-Wave field better than the same network given CT alone. "
          "Testable predictions: (i) the linear model reproduces a focused bowl and the bone formula agrees with "
          "k-Wave; (ii) on heads it has never seen, the physics-guided network has lower whole-field and focus "
          "error than both the linear model and a CT-only twin; and (iii) disagreement among several networks "
          "flags the heads where the prediction should not be trusted, so a go / re-aim call can be made live.",
          fill="E8DDF2")
    body(doc, "Build and validate a 3D delay-and-sum model of a 256-element array focused through a real skull, "
              "and analyse it with z-plane methods. Success criterion: free-field focus within 0.1 mm of "
              "O'Neil's solution [7], the bone formula within k-Wave, and the corrected focus within 0.5 mm of "
              "the target.", lead="Aim 1.")
    body(doc, "Build the deep-learning decision box: a 3D network that corrects the linear model toward k-Wave, "
              "tested on heads it has never seen, and a rule that turns its prediction into GO, RE-AIM or UNSURE. "
              "Success criterion: lower error than the linear model and a CT-only twin on unseen heads, and "
              "agreement with k-Wave on at least 90% of the GO / RE-AIM calls it makes.", lead="Aim 2.")
    body(doc, "Show the model's and the network's fields live in 3D Slicer [9], with the transducer and target "
              "under the operator's control. Success criterion: at least 5 updates per second while the target "
              "is dragged, matching the offline model.", lead="Aim 3.")

    # ---- 2. Background and significance
    h1(doc, "2. BACKGROUND AND SIGNIFICANCE")
    h2(doc, "2.1 The array and the skull as signals and systems")
    body(doc, "A phased-array transducer is a spatial filter. Each element is delayed so that its wave reaches "
              "the target with the others: delay-and-sum beamforming [5], the same operation we first built for "
              "a four-microphone array, run in transmit. A delay is the system z^(-D), an array is a polynomial "
              "in z, and the field is a linear superposition [6]; O'Neil solved the focused bowl in closed form "
              "in 1949 [7]. The skull breaks the simple picture. Bone carries sound almost twice as fast as soft "
              "tissue and its thickness changes from place to place, so waves from different parts of the "
              "transducer arrive out of step. To first order each element just gets an extra time shift and a "
              "loss, which keeps the model linear and fast, but refraction, shear waves and layered bone are "
              "left out.")
    h2(doc, "2.2 Prior computational work and its limitations")
    body(doc, "An international benchmark of eleven full-wave solvers found median differences below 10% in focal "
              "pressure and 1 mm in position [1], and against hydrophone measurements through human skulls k-Wave "
              "was off by 15% in pressure and 2.7 mm in position on average [3]. But one 3D run takes minutes to "
              "hours. Park and colleagues ran a 3D conditional GAN in 3D Slicer [9] at 5 Hz [4]; TUSNet predicts "
              "2D fields and phase corrections in 21 ms [10]; DeepTFUS, trained on the public TFUScapes set of "
              "2,483 3D k-Wave simulations through 125 skulls, predicts the full 3D field from CT [11]. None of "
              "them uses the physics it could get for free, and none says when its answer is unreliable.")
    h2(doc, "2.3 Significance")
    body(doc, "Deep targets such as thalamic nuclei are only a few millimetres across, so a focus that lands 2 to "
              "3 mm away can treat the wrong tissue. The energy the bone absorbs heats the skull, which caps how "
              "much power can be sent through it, so every lost fraction of focal pressure costs treatment "
              "margin [2]. Public data make a fair test possible on a student budget: a benchmark skull [1], and "
              "TFUScapes [11] k-Wave fields with fixed person-level splits and released DeepTFUS weights.")
    boxed(doc, "Problem statement.",
          "Clinicians need a skull-aware prediction of where the focus will land, fast enough to use while the "
          "transducer is being positioned, and a reason to trust it. Full-wave solvers are trustworthy but slow. "
          "Learned surrogates are fast but opaque and data-hungry. Neither tells the operator when a prediction "
          "should not be believed.")

    # ---- 3. Innovation
    h1(doc, "3. INNOVATION")
    body(doc, "The network starts at our linear field and learns only the residual, and a CT-only twin with the "
              "same data and loss measures what that buys.", lead="Physics as an input, not something to relearn.")
    body(doc, "Five networks vote; when their peaks disagree by more than 2 mm the case goes to k-Wave instead of "
              "being guessed.", lead="Disagreement that triggers a solver call.")
    body(doc, "The z-plane view explains grating lobes and delay rounding, so design choices (a spiral layout, a "
              "10 MHz clock) come with a reason.", lead="A course-level signal model that stays inspectable.")
    body(doc, "Eleven models on the same splits, loss and metrics as DeepTFUS, with bootstrap intervals and sign "
              "tests, trained on a laptop GPU.", lead="A fair, open benchmark.")

    # ---- 4. Approach
    h1(doc, "4. APPROACH")
    h2(doc, "4.1 Overview, data and rigor")
    body(doc, "Aim 1 builds the linear model, Aim 2 learns its correction and turns it into a decision, and Aim 3 "
              "puts both in front of the operator (Fig. 1). Only public data are used (Table 1). Training, "
              "validation and test heads are different people; results are medians over the test heads with "
              "95% bootstrap intervals, and paired comparisons use a sign test.")
    para(doc, "Table 1. Datasets and tools.", size=9.5, bold=True, before=2, after=1).paragraph_format.keep_with_next = True
    table(doc, [
        ["Source", "What it contains", "Used for"],
        ["Aubry et al. benchmark skull [1] (public)", "Inner and outer skull surfaces, bone properties", "Aim 1 head model, Aim 3 demo"],
        ["TFUScapes [11] (Hugging Face, CC BY-NC)", "2,483 3D k-Wave fields, 500 kHz bowl, 125 skulls, 256^3 at 0.5 mm",
         "Aim 2 training (255 sims, 85 skulls), validation (20 sims, 10 skulls) and test (10 sims, 5 skulls)"],
        ["DeepTFUS reproduction (public weights)", "Pretrained 3D network, 3.4 M weights", "Aim 2 comparison"],
        ["k-Wave 1.4.1 [8]", "Full-wave acoustic solver", "Aim 1 check of the bone formula"],
        ["MATLAB, PyTorch, 3D Slicer 5.12 [9]", "Model, network training, display", "All aims"],
    ], [2.3, 2.9, 2.3], size=8.5)
    figure(doc, fig1, "Figure 1. Project schematic.",
           "Blue: the MATLAB model (Aim 1) turns a pose and target into firing delays and a 3D field, checked "
           "in the z-plane. Purple: the decision box (Aim 2). A 3D U-Net trained on public k-Wave simulations "
           "takes the CT and the linear model's field and outputs a corrected field. A rule on five such networks "
           "turns that into GO, RE-AIM or UNSURE. Green: 3D Slicer (Aim 3) shows the result and sends back a new pose.", width=6.0)

    h2(doc, "4.2 Aim 1: A linear model of focusing through the skull")
    body(doc, "A spherical bowl (150 mm radius of curvature, 180 mm aperture) carries 256 piston elements "
              "on a sunflower spiral, driven at 500 kHz. The head is the benchmark skull [1] on a 1 mm grid. "
              "For each element a straight ray to the target gives the bone thickness and the angle of "
              "incidence. The bone there is treated as a flat plate, and the transmission formula for a plate "
              "(reflections at both faces, echoes inside the bone, absorption) gives a time shift and a "
              "loss. The focusing law fires element n at tau_n = max(t) - t_n with t_n = d_n/c + dt_n. "
              "Because everything is linear, the field for any setting is one matrix product, p = E w, with E "
              "computed once (153,900 points by 256 elements).", lead="Approach.")
    body(doc, "Without a skull the model matches O'Neil's solution: -6 dB focal length 18.00 against 18.06 mm "
              "and width 3.44 against 3.53 mm, and it passes 11 of 11 automatic checks. The plate formula agrees "
              "with k-Wave on a 6.5 mm bone plate tilted up to 28 degrees within 0.02 in transmitted amplitude "
              "and 6 degrees in phase. Through the skull, the plain focusing law moves the focus 1.24 mm and "
              "cuts the peak from 1.07 to 0.33 MPa. Adding each element's time shift restores the position "
              "(0.07 mm) and raises the peak to 0.50 MPa (Fig. 2, Table 2), equal to the sum of the element "
              "contributions, so no timing change can do better. The rest was reflected or absorbed by bone.",
         lead="Results.")
    body(doc, "A delay is the system z^-D, so a row of M elements with weights w_m is the FIR filter "
              "sum w_m z^m, read on the unit circle at z = exp(j psi), psi = 2 pi (d/lambda)(sin theta - sin "
              "theta_0). Its zeros are the beam's nulls, and real angles reach an arc 2d/lambda turns long "
              "(Fig. 3). Past half a wavelength the arc wraps past z = 1 again: a grating lobe. A regular grid "
              "at our 10 mm spacing has one 8.3 dB below the focus; the sunflower spiral keeps everything 10 mm "
              "from the focus below -27.9 dB. Rounding delays to a clock fs leaves sinc(f0/fs) of the focal "
              "pressure: 0.902 simulated against 0.900 predicted at 2 MHz, so a 10 MHz clock suffices.",
         lead="z-plane analysis.")
    figure(doc, FIG / "fus3d_field.png", "Figure 2. Pressure field through the skull (Aim 1).",
           "(A) Plain focusing law. (B) With skull correction. Three slices through the target and a 3D view of "
           "the elements. Colour is pressure in dB relative to the corrected peak; the cross marks the target "
           "and the star the focus. White lines are the bone surfaces.", width=4.2)
    para(doc, "Table 2. Focus metrics (1 mm grid; pressures scaled to 1 MPa at the focus in water).",
         size=9.5, bold=True, before=2, after=1).paragraph_format.keep_with_next = True
    table(doc, [
        ["Case", "Peak (MPa)", "Target error (mm)", "-6 dB focus (mm)", "Isppa (W/cm^2)", "MI"],
        ["No skull", "1.07", "0.06", "3.0 x 3.0 x 13.3", "38.4", "1.52"],
        ["Skull, no correction", "0.33", "1.24", "3.9 x 3.7 x 15.0", "3.7", "0.47"],
        ["Skull, corrected", "0.50", "0.07", "3.3 x 3.0 x 13.2", "8.3", "0.70"],
    ], [1.9, 1.0, 1.3, 1.5, 1.1, 0.7], size=9)
    figure(doc, FIG / "dsp_zplane_array.png", "Figure 3. The array as an FIR filter (z-plane analysis, Aim 1).",
           "Top: zeros (o) of the array polynomial, poles (x) at the origin, and the arc of the unit circle that "
           "real angles reach (blue). Bottom: the beam pattern; each zero on the arc is a null. (A) 8 elements at "
           "lambda/2. (B) At 2 lambda the arc wraps four times, so the main lobe repeats (grating lobes). (C) "
           "Chebyshev weights hold side lobes at -30 dB. (D) Our first 4-microphone array: its arc reaches no "
           "zero, so a 600 Hz interferer at -40 degrees loses only 1.4 dB. From matlab/dsp_zplane_analysis.m.",
           width=5.2)

    h2(doc, "4.3 Aim 2: A physics-guided deep-learning decision box")
    body(doc, "A network that learns everything from data must rediscover wave physics; given our linear "
              "field, it only has to learn the difference to k-Wave.", lead="Rationale.")
    body(doc, "A small fully connected network (3 x 256 units), trained on our model of the benchmark skull, "
              "learned each element's skull time shift: on 200 unseen set-ups its delays gave a median 97% "
              "(worst 84%) of the exactly corrected pressure, against 64% (worst 11%) uncorrected. The correction "
              "is learnable; the catch is that this network only knows our model of one skull.",
         lead="Exp. 2a, Learning the skull correction.")
    body(doc, "We put our model onto the TFUScapes geometry: 2,000 points of each transducer surface act as "
              "in-phase sources with straight-ray skull time shifts and losses from the CT, giving a free-field "
              "and a \"phase screen\" field. A 3D U-Net [12] (four levels, 1.4 M weights) takes CT, transducer "
              "surface and both linear fields at 96^3 (1.33 mm voxels) and outputs a correction added to the "
              "phase-screen field, so it starts at our model; a twin gets CT and transducer only. Loss and "
              "metrics are those of DeepTFUS [11]; 60 epochs take 82 min on a laptop RTX 3050. With the same "
              "inputs we also tried an ensemble of five U-Nets, a conditional GAN, a transformer on a 12^3 grid "
              "of convolutional features (also JEPA-pretrained [13]), a long-convolution network [14] (FFT "
              "filters, a learned LTI system per channel) and an energy-based transformer [15].",
         lead="Exp. 2b, A 3D field network trained on k-Wave.")
    para(doc, "Table 3. 3D field prediction on 10 unseen test simulations (5 skulls): medians, with a 95% bootstrap interval for the error.",
         size=9.5, bold=True, before=2, after=1).paragraph_format.keep_with_next = True
    B = read_bench()
    shown = [  # (name in bench_summary.csv, name in the report)
        ("Linear model, skull ignored", "Linear model, skull ignored (ours)"),
        ("Linear model, phase screen", "Linear model, phase screen (ours)"),
        ("DeepTFUS pretrained (256^3)", "DeepTFUS reproduction, pretrained, 256^3 [11]"),
        ("U-Net, CT only", "U-Net, CT only"),
        ("cGAN + linear model", "Conditional GAN + linear model"),
        ("Transformer U-Net + linear", "Transformer + linear model"),
        ("Transformer U-Net + linear, JEPA-pretrained", "Transformer + linear, JEPA-pretrained"),
        ("Energy-based transformer", "Energy-based transformer + linear"),
        ("Long-conv U-Net + linear", "Long-convolution + linear model"),
        ("U-Net + linear model", "U-Net + linear model, residual"),
        ("Ensemble of 5 (U-Net + linear)", "Ensemble of 5 U-Nets + linear"),
    ]
    rows = [["Model", "Relative L2 error [95% CI]", "Focus position error", "Pressure error at true focus",
             "Focal overlap (IoU)"]]
    for key, label in shown:
        if key in B:                     # a model whose run has not finished is simply left out
            r = B[key]
            rows.append([label, "%.3f [%.2f, %.2f]" % (r["relative_l2"], r["relative_l2_lo"], r["relative_l2_hi"]),
                         "%.1f mm" % r["focal_position_error_mm"], "%.2f" % r["focal_pressure_error"],
                         "%.2f" % r["focal_iou_fwhm"]])
    table(doc, rows, [2.5, 1.45, 1.1, 1.3, 1.15], size=8.5)
    figure(doc, FIG / "nn3d_compare.png", "Figure 4. One unseen test head, slice through the k-Wave focus.",
           "CT in grey, pressure (each scaled to its own peak) in colour. Here the CT-only network places the "
           "peak closer (1.9 against 5.7 mm), though over all 10 heads the physics-guided one is better. Data: [11].", width=5.2)
    body(doc, "Given our model as input, the network's whole-field error fell from 0.347 to 0.222 and its focus "
              "error from 3.6 to 1.9 mm, better on all 10 test heads (sign test p = 0.002). It also beat the "
              "pretrained DeepTFUS reproduction on all 10, though that one is scored at 256^3 (0.384 on its "
              "full 597-field test set). More complex networks did not clearly help: the ensemble beat a single "
              "network on all 10 heads but only by 0.005; the transformer and long-convolution networks stayed "
              "inside its interval with three times the weights; JEPA, whose features partly collapsed, changed "
              "little; the energy-based transformer was worse on 9 of 10 (0.248, focus 4.6 mm) and 3.5 times "
              "slower; the GAN was worse on all 10. The physics input, not the network type, made the difference.",
         lead="Results.")
    body(doc, "GO if the ensemble's peak lies within 2 mm of the target (the bowl's geometric focus) and not in "
              "bone; UNSURE, asking for k-Wave, if the five networks' peaks are over 2 mm apart; else RE-AIM. "
              "Scored against the same rule on the k-Wave field, it was right on 15 of 19 validation heads it "
              "answered (1 unsure) and 4 of 4 test heads (6 unsure), where the networks' spread tracked their "
              "real focus error (rank correlation 0.62). k-Wave's peak lies 2 to 19 mm from the geometric focus "
              "on every test head, so no GO call could be tested. Dose and bone hot-spot checks are not included.",
         lead="Exp. 2c, From prediction to decision.")

    h2(doc, "4.4 Aim 3: Live guidance in 3D Slicer")
    body(doc, "MATLAB and 3D Slicer exchange three small files (no extension needed): pose, target and "
              "settings one way, a 45 x 45 x 76 pressure grid and focus metrics back (Fig. 5). MATLAB takes 40 to "
              "60 ms and Slicer about 45 ms to draw, about ten updates per second. A switch selects the skull "
              "correction from the ray tracer or the Exp. 2a network (0.49 against 0.50 MPa at the demo pose); a "
              "second scene shows the Exp. 2b networks beside k-Wave on any test head.",
         lead="Approach and results.")
    figure(doc, FIG / "slicer_live.png", "Figure 5. Live view in 3D Slicer (Aim 3).",
           "Slice views through the focus, the skull (cut open) and brain, and the 256 elements coloured by "
           "firing delay. The panel holds the pose sliders, the correction switches and the metrics MATLAB returns.",
           width=2.8)

    h2(doc, "4.5 Potential problems, early-warning signs and mitigation")
    para(doc, "Table 4. Success and non-success for each aim, what we observed, and the mitigation.",
         size=9.5, bold=True, before=2, after=1).paragraph_format.keep_with_next = True
    table(doc, [
        ["Aim", "Success looks like (achieved)", "Non-success / early-warning sign (observed)", "Mitigation"],
        ["1. Linear model",
         "Matches O'Neil within 0.1 mm, bone formula matches k-Wave, corrected focus within 0.5 mm. "
         "Achieved: 0.06 mm; 0.02 amplitude and 6 degrees; 0.07 mm.",
         "Disagrees with k-Wave on real skulls (refraction, shear, layered bone). Seen: 4.0 mm median focus "
         "miss on TFUScapes heads.",
         "Keep it as an input and let a network learn what it misses (Aim 2); bone density from CT, shear waves."],
        ["2. Decision box",
         "Beats the linear model and CT-only twin; at least 90% agreement with k-Wave. Achieved: 0.222 vs "
         "0.599 and 0.347; 1.9 vs 4.0 and 3.6 mm.",
         "Physics input fails on some heads (Fig. 4), or too many UNSURE calls. Seen: 6 of 10 test heads "
         "UNSURE; 19 of 23 (83%) agreement, below 90%.",
         "All 597 test fields at higher resolution; thresholds set on validation heads; aim at the k-Wave "
         "focus; fine-tune on heads marked unsure."],
        ["3. Live Slicer",
         "At least 5 updates per second, matching the offline model. Achieved: about 10 per second; "
         "correction off reproduces Table 2.",
         "Slow or irregular redraws. Seen: with the window in the background some redraws took half a second "
         "(about 2 per second); cause not found.",
         "Run the decision-box network beside Slicer (49 ms per field); lower resolution while dragging; "
         "profile on a second machine."],
    ], [1.0, 2.15, 2.15, 2.2], size=8)

    h2(doc, "4.6 Timeline and milestones (2-year follow-on)")
    body(doc, "Done in this course: Aims 1 to 3 at 96^3 on 10 test fields. Planned: M6, all 597 TFUScapes test "
              "fields at full resolution (go/no-go: physics-guided error still below CT-only). M12, decision "
              "thresholds set on validation heads and aimed at the k-Wave focus (go/no-go: at least 90% agreement). "
              "M18, bone density, shear waves and dose checks added to the linear model. M24, hydrophone checks "
              "through ex-vivo skulls [3]; code and benchmark released.")

    h2(doc, "4.7 Summary: from predictions to decisions")
    para(doc, "Table 5. Each prediction of the hypothesis, how it was tested, and the outcome.",
         size=9.5, bold=True, before=2, after=1).paragraph_format.keep_with_next = True
    table(doc, [
        ["Prediction (from hypothesis)", "Test and metric", "Outcome"],
        ["(i) Linear model reproduces a focused bowl; bone formula agrees with k-Wave",
         "O'Neil focal size; k-Wave plate test; Table 2", "Supported (18.00 vs 18.06 mm; 0.07 mm corrected focus)"],
        ["(ii) Physics input beats CT alone on unseen heads",
         "Relative L2 and focus error, 10 test heads, sign test", "Supported (0.222 vs 0.347; 1.9 vs 3.6 mm; p = 0.002)"],
        ["(ii) A more complex network adds further",
         "Same benchmark, 11 models (Table 3)", "Not supported (best 0.217 vs 0.222)"],
        ["(iii) Network disagreement flags unreliable heads; decision agrees with k-Wave",
         "Rank correlation of spread vs error; agreement on answered calls", "Partly (0.62; 83%, 7 unsure; GO untested)"],
        ["(iii) The result can be used live", "Slicer update rate", "Supported (about 10 per second)"],
    ], [2.7, 2.4, 2.4], size=8)

    # ---- 5. Discussion
    h1(doc, "5. DISCUSSION")
    body(doc, "Every architecture given our linear field beat the same U-Net given CT alone, and the best four "
              "landed within 0.015 of each other, so the physics input mattered more than the network. The "
              "decision box is the weaker part: it declined 6 of 10 test heads, and its GO call is untested.",
         lead="Interpreting outcomes.")
    body(doc, "Everything here is simulation. The 96^3 grid is coarse and the test set is 10 simulations from 5 "
              "skulls. The linear model uses straight rays and a single benchmark skull and ignores shear waves. "
              "Dose and bone heating are not checked, which a clinical decision would need.", lead="Limitations.")
    body(doc, "Running k-Wave for every pose was rejected as too slow. A CT-only network was kept as a baseline, "
              "not the method, since it has to rediscover wave physics. Larger architectures were tested rather "
              "than assumed, and gave no clear gain.", lead="Alternative strategies considered.")
    body(doc, "Code: github.com/myreddyparthiv-code/acoustic-beamforming. TFUScapes is CC BY-NC, so no data or "
              "trained weights are redistributed; scripts rebuild every table and figure from the public data.",
         lead="Data and code sharing.")
    body(doc, "A linear model built from course ideas (delays, superposition, pole-zero analysis, sampling), "
              "used as the input to a 3D network, cut the error by a third and the focus error by half on "
              "unseen skulls. Next steps are in the timeline (Sec. 4.6).", lead="Conclusion and future directions.")

    # ---- references
    h1(doc, "REFERENCES")
    for ref in [
        "[1] Aubry J-F, Bates O, et al. Benchmark problems for transcranial ultrasound simulation: Intercomparison of compressional wave models. J Acoust Soc Am 2022;152:1003. doi:10.1121/10.0013426",
        "[2] Angla C, Larrat B, et al. Transcranial ultrasound simulations: A review. Med Phys 2022. doi:10.1002/mp.15955",
        "[3] Krokhmal AA, Simcock IC, et al. A comparative study of experimental and simulated ultrasound beam propagation through cranial bones. Phys Med Biol 2025. doi:10.1088/1361-6560/ada19d",
        "[4] Park TY, Koh H, et al. Real-time acoustic simulation framework for tFUS: A feasibility study using navigation system. NeuroImage 2023. doi:10.1016/j.neuroimage.2023.120411",
        "[5] Van Veen BD, Buckley KM. Beamforming: a versatile approach to spatial filtering. IEEE ASSP Mag 1988;5(2):4-24.",
        "[6] Oppenheim AV, Willsky AS, Nawab SH. Signals and Systems, 2nd ed. Prentice Hall; 1997.",
        "[7] O'Neil HT. Theory of focusing radiators. J Acoust Soc Am 1949;21:516-526.",
        "[8] Treeby BE, Cox BT. k-Wave: MATLAB toolbox for the simulation and reconstruction of photoacoustic wave fields. J Biomed Opt 2010;15(2):021314.",
        "[9] Fedorov A, et al. 3D Slicer as an image computing platform for the Quantitative Imaging Network. Magn Reson Imaging 2012;30:1323-1341.",
        "[10] Naftchi-Ardebili K, Singh K, et al. A deep-learning model for one-shot transcranial ultrasound simulation and phase aberration correction. Med Phys 2025. doi:10.1002/mp.70259",
        "[11] Srivastav V, Puel J, Vappou J, Van Houten E, et al. A skull-adaptive framework for AI-based 3D transcranial focused ultrasound simulation. arXiv:2505.12998, 2025 (TFUScapes dataset and DeepTFUS).",
        "[12] Cicek O, Abdulkadir A, et al. 3D U-Net: Learning dense volumetric segmentation from sparse annotation. MICCAI 2016. doi:10.1007/978-3-319-46723-8_49",
        "[13] Assran M, Duval Q, Misra I, et al. Self-supervised learning from images with a joint-embedding predictive architecture. CVPR 2023:15619-29. arXiv:2301.08243",
        "[14] Poli M, Massaroli S, Nguyen E, et al. Hyena hierarchy: Towards larger convolutional language models. ICML 2023. arXiv:2302.10866",
        "[15] Gladstone A, Nanduru G, Islam MM, et al. Energy-based transformers are scalable learners and thinkers. arXiv:2507.02092, 2025.",
    ]:
        para(doc, ref, size=8, after=0)

    para(doc, "AI use disclosure. The simulation and training code, the figures and the first draft of this "
              "report were produced with Claude (Anthropic). [Team: state here what you checked, changed and rewrote.]",
         size=8.5, italic=True, before=6, after=0)

    doc.save(str(OUT))
    print("Saved", OUT)


if __name__ == "__main__":
    build()
