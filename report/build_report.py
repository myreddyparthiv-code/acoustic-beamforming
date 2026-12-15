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


def spacer(doc):
    """A small gap after a table or box. An empty paragraph at 11 pt would leave a whole blank line."""
    sp = doc.add_paragraph(); sp.paragraph_format.space_after = Pt(0)
    sp.add_run("").font.size = Pt(5)
    sp.paragraph_format.line_spacing = Pt(6)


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
    spacer(doc)
    return t


def boxed(doc, lead, text, fill="DCE9F5"):
    t = doc.add_table(rows=1, cols=1)
    t.style = "Table Grid"
    cell = t.cell(0, 0); cell.width = Inches(7.5); shade(cell, fill)
    p = cell.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.add_run(lead + " ").bold = True
    p.add_run(text)
    spacer(doc)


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
    spacer(doc)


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
              "project report. Team: Parthiv Myreddy, Vedant Vinayak Banke, Bhoomika Somashekar. All results are from simulation; "
              "nothing here is a measurement.",
         size=9, italic=True, align=WD_ALIGN_PARAGRAPH.CENTER, after=2)

    # Text below is the team's own wording (pasted 2026-12-11), with only factual errors and broken
    # sentences corrected. Section order: Introduction -> Aims -> Aim 1-3 -> Conclusion.
    # ---- 1. Introduction and background
    h1(doc, "1. INTRODUCTION AND BACKGROUND")
    # Team's own introduction (DSP_report.pdf, 2026-12-15), with typos, an uncited claim and broken sentences fixed.
    body(doc, "Transcranial focused ultrasound (tFUS) is a way to send sound waves through the intact skull and "
              "focus them on a small spot deep in the brain. It is non-invasive, so it does not need any surgery. "
              "The sound is created by a curved transducer, shaped like a bowl, that carries many small elements. "
              "Each element sends out its own wave, and the waves are timed to meet at one point. The main purpose "
              "of the device is to deliver energy to a precise place in the brain. At high power it can destroy a "
              "small piece of tissue, for example to treat tremor. It can also open the blood-brain barrier for a "
              "short time so that drugs can pass, and at lower intensities it can change how neurons fire. More "
              "than fifty clinical trials of tFUS are in progress [10], and navigation systems are being built to "
              "show doctors where the focus will land [4]. The targets are small (thalamic nuclei are only a few "
              "millimetres across), so a focus that lands a few millimetres away can treat the wrong tissue [1,2].")
    body(doc, "The firing time of each element is set by beamforming. In delay-and-sum beamforming [5], each "
              "element is delayed so that all the waves reach the target at the same time and add up, which makes "
              "the array act as a spatial filter. A delay of D samples is the system z^(-D), so a row of elements "
              "is a polynomial in z, which is an FIR filter [6]. Because the system is linear, the total field is "
              "the sum of the fields of the single elements. O'Neil gave an exact formula for the field of a "
              "focused bowl in 1949 [7]. The skull is a problem for this method. Bone changes the speed of sound, "
              "bends the beam and absorbs part of the energy as heat. Because the heating of bone must be kept "
              "within a safe limit, the power cannot simply be raised to make up for the loss, so the shape and "
              "thickness of the skull directly affect the treatment [2]. Beamforming can help, because the delay "
              "of each element can be changed to account for the bone it passes through, but to change the delays "
              "correctly we need to predict where the focus will land.")
    body(doc, "Computer simulation can do this. A comparison of 11 simulation tools found median differences of "
              "less than 10% in focal pressure and less than 1 mm in focus position [1]. In tests with real human "
              "skulls, k-Wave [8] differed from hydrophone measurements by 15% in pressure and 2.7 mm in focus "
              "position on average [3]. The problem is time, because one 3D k-Wave simulation can take minutes to "
              "hours. Deep learning is much faster: TUSNet computes 2D pressure fields and phase corrections in "
              "21 ms [10], and Park et al. ran a 3D conditional GAN inside 3D Slicer [9] at 5 Hz [4]. These "
              "networks have limits. They are usually trained on thousands of simulations [11], they cannot "
              "explain their answers, and they give no warning when a new patient's head is very different from "
              "the heads they were trained on. A delay-and-sum model is fast, so we use it as the starting point. "
              "Public data let us test this idea on a small budget: the benchmark skull of Aubry et al. [1], the "
              "TFUScapes dataset of k-Wave fields and the released DeepTFUS weights [11]. Our question is whether "
              "a network that starts from the linear model can beat DeepTFUS and a CT-only network on heads it "
              "has never seen.")
    boxed(doc, "Problem statement.",
          "Doctors need a prediction of where the focus will land that accounts for the skull, is fast enough to "
          "use while the transducer is being placed, and comes with a reason to trust it. Full-wave solvers can "
          "be trusted but are slow. Learned models are fast, but they are hard to explain and need a lot of data. "
          "Neither tells the operator when a prediction should not be believed.")
    boxed(doc, "Goals and hypotheses.",
          "We combine the two approaches. A linear delay-and-sum model gives a fast first answer that can be "
          "explained, and a 3D network trained on k-Wave learns only the correction to it. We have three "
          "hypotheses: (i) the linear model reproduces a focused bowl and explains how the skull shifts and "
          "weakens the focus; (ii) a network that is given this model as an input predicts the k-Wave field more "
          "accurately than the same network given the CT alone; and (iii) the result can drive a decision to go "
          "ahead or to re-aim the transducer, shown live in 3D Slicer.",
          fill="E8DDF2")

    # ---- 2. Aims
    h1(doc, "2. SPECIFIC AIMS AND APPROACH")
    body(doc, "Implement and validate a 3D delay-and-sum simulation of a 256-element array focused through a "
              "real skull, and analyze it with z-plane plots.", lead="Aim 1.")
    body(doc, "Train a 3D network that takes the linear model's field as input and learns the difference to "
              "k-Wave, test it on unseen heads, and turn its prediction into a GO / RE-AIM / UNSURE decision.",
         lead="Aim 2.")
    body(doc, "Display treatment planning and simulation results live in 3D Slicer (Fig. 1).", lead="Aim 3.")
    para(doc, "Table 1. Datasets and tools.", size=9.5, bold=True, before=2, after=1).paragraph_format.keep_with_next = True
    table(doc, [
        ["Source", "What it contains", "Used for"],
        ["Aubry et al. benchmark skull [1] (public)", "Skull surfaces, bone properties", "Aim 1 head model, Aim 3 demo"],
        ["TFUScapes [11] (Hugging Face, CC BY-NC)", "2,483 3D k-Wave fields: 500 kHz bowl, 125 skulls, 256^3 at 0.5 mm",
         "Aim 2: train 255 sims (85 skulls), val 20 (10), test 10 (5)"],
        ["DeepTFUS reproduction (public weights)", "Pretrained 3D network, 3.4 M weights", "Aim 2 comparison"],
        ["k-Wave 1.4.1 [8]", "Full-wave acoustic solver", "Aim 1 check of the bone formula"],
        ["MATLAB, PyTorch, 3D Slicer 5.12 [9]", "Model, network training, display", "All aims"],
    ], [2.45, 2.75, 2.3], size=8)
    figure(doc, fig1, "Figure 1. Project schematic.",
           "Blue: the MATLAB model (Aim 1) turns a pose and target into firing delays and a 3D field, checked "
           "in the z-plane. Purple: the decision box (Aim 2). A 3D U-Net trained on public k-Wave simulations "
           "takes the CT and the linear model's field and outputs a corrected field. A rule on five such networks "
           "turns that into GO, RE-AIM or UNSURE. Green: 3D Slicer (Aim 3) shows the result and sends back a new pose.", width=5.4)

    # ---- 3. Aim 1
    h1(doc, "3. AIM 1: A LINEAR MODEL OF FOCUSING THROUGH THE SKULL")
    body(doc, "We use a bowl with a 150 mm radius of curvature and 180 mm aperture, carrying 256 piston elements "
              "in a sunflower spiral and driven at 500 kHz. The head is the benchmark skull [1] on a 1 mm grid. "
              "For each element, a straight ray to the target gives the bone thickness and angle; we model the "
              "bone there as a flat plate, accounting for reflection at both faces, echoes inside the bone and "
              "absorption, which gives each element a time shift and a loss. The standard focusing law "
              "tau_n = max(t) - t_n, with t_n = d_n/c + dt_n, sets when each element fires. Because the model is "
              "linear, computing E once (153,900 points x 256 elements) lets us compute any field as p = E w.",
         lead="Approach.")
    body(doc, "Without a skull the model matches O'Neil's solution (11 of 11 automatic checks passed): -6 dB focal "
              "length 18.00 mm vs 18.06 mm, width 3.44 mm vs 3.53 mm. For a 6.5 mm bone plate tilted up to 28 "
              "degrees, the plate formula agreed with k-Wave within 0.02 in transmitted amplitude and 6 degrees in "
              "phase. Focusing through the skull with the plain focusing law moved the focus 1.24 mm and cut the "
              "peak pressure from 1.07 to 0.33 MPa. Adding each element's time shift brought the focus back to "
              "0.07 mm from the target and raised the peak to 0.50 MPa (Fig. 2, Table 2), equal to the sum of the "
              "element contributions, so no timing change can do better.", lead="Results.")
    body(doc, "A row of M elements with weights w_m is the FIR filter H(z) = sum w_m z^m. Evaluated on the unit "
              "circle at z = exp(j psi), where psi = 2 pi (d/lambda)(sin theta - sin theta_0), it gives the beam "
              "pattern, and the zeros of H(z) are the nulls of the beam. Real angles cover an arc of the unit "
              "circle 2d/lambda turns long (Fig. 3); once the spacing exceeds half a wavelength the arc wraps past "
              "z = 1 again, which forms a grating lobe. A regular grid at our 10 mm spacing has one grating lobe "
              "8.3 dB below the focus, while the sunflower spiral keeps everything 10 mm from the focus below "
              "-27.9 dB. Rounding the delays to a clock of rate fs leaves sinc(f0/fs) of the focal pressure: 0.902 "
              "(simulated) vs 0.900 (theory) at a 2 MHz clock, so a 10 MHz clock is more than enough.",
         lead="z-plane analysis.")
    figure(doc, FIG / "fus3d_field.png", "Figure 2. Pressure field through the skull for the two firing strategies (Aim 1).",
           "(A) Standard focusing law. (B) With the skull correction. Three slices through the target and a 3D "
           "view of the elements are shown. Colour is pressure in dB relative to the corrected peak; a cross "
           "marks the target, a star the focus, and white lines the bone surfaces.", width=3.5)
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
           "Chebyshev weights hold the side lobes at -30 dB. (D) Our first 4-microphone mini-project: its "
           "polynomial has no zeros on the arc, so a 600 Hz tone at -40 degrees drops only 1.4 dB. From "
           "matlab/dsp_zplane_analysis.m.", width=4.3)
    outcome(doc,
            "Free-field focus within 0.1 mm of O'Neil, bone formula in agreement with k-Wave, and corrected focus "
            "within 0.5 mm of the target. Achieved: 0.06 mm; 0.02 in amplitude and 6 degrees in phase; 0.07 mm.",
            "Poor agreement with k-Wave on real heads (refraction, shear waves, layered bone). Seen: on TFUScapes "
            "heads our focus is a median 4.0 mm from the k-Wave focus.",
            "Use the linear field as an input to a physics-guided deep-learning decision box (Aim 2), and refine "
            "the physics: bone density from CT instead of a constant, shear waves, and a whole-skull 3D k-Wave "
            "comparison.")

    # ---- 4. Aim 2
    h1(doc, "4. AIM 2: A PHYSICS-GUIDED DEEP-LEARNING DECISION BOX")
    body(doc, "Since the network starts from the linear field, it only has to learn the difference to k-Wave.",
         lead="Rationale.")
    body(doc, "We trained a small fully connected network (3 layers of 256 units) to predict the time shift each "
              "element's wave picks up crossing the skull, using our model of the benchmark skull. On 200 unseen "
              "set-ups (different targets and positions), its delays gave a median 97% (worst 84%) of the exactly "
              "corrected pressure, against 64% (worst 11%) with no correction. So the skull correction can be "
              "learned with a fairly simple network; the drawback is that this network only knows our model of "
              "one skull, so a new skull would need new training.", lead="Exp. 2a, Learning the skull correction.")
    body(doc, "We put our linear model onto the TFUScapes geometry: 2,000 points on the transducer surface act as "
              "in-phase sources, each with the straight-ray time shift and loss through the CT, giving a "
              "free-field and a \"phase screen\" field. A 3D U-Net [12] (4 levels, 1.4 M parameters) takes the "
              "CT, the transducer surface and both linear fields at 96^3 (1.33 mm voxels) and predicts a "
              "correction that is added to the phase-screen field; a twin network gets only the CT and "
              "transducer. Loss and metrics are the same as DeepTFUS [11]. On a laptop RTX 3050, 60 epochs take "
              "82 minutes. Training, validation and test sets are different people. With the same inputs, data "
              "and loss we also tried: an ensemble of five U-Nets; a conditional GAN; a transformer on a 12^3 grid "
              "of convolutional features, with and without JEPA pretraining [13]; a long-convolution network [14]; "
              "and an energy-based transformer [15].",
         lead="Exp. 2b, A 3D field network trained on k-Wave.")
    para(doc, "Table 3. Results on 10 test simulations (5 skulls) not seen during training: medians, with a 95% bootstrap interval for the error.",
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
           "CT in grey, pressure (each scaled to its own peak) in colour. On this head the CT-only network places "
           "its peak closer to the k-Wave focus than the physics-guided network (1.9 vs 5.7 mm); over all 10 test "
           "heads, the physics-guided network is better. Data: [11].", width=4.4)
    body(doc, "With the linear model as input, the U-Net's whole-field error fell from 0.347 to 0.222 and its "
              "median focus error from 3.6 to 1.9 mm (lower on all 10 test fields, sign test p = 0.002, and on 7 of "
              "10, respectively). For comparison we included the same network "
              "trained without the physics input (CT only) and the published DeepTFUS model with its released "
              "weights; ours beat DeepTFUS on all 10 heads, although DeepTFUS is scored here at 256^3 (it reaches "
              "0.384 on its full 597-field test set). The ensemble of five U-Nets beat a single network on all 10 "
              "heads, but only slightly (0.217 vs 0.222); the transformer and long-convolution networks stayed within its interval "
              "with three times as many parameters; and JEPA, whose features partly collapsed, changed little. "
              "The physics input matters much more than the network architecture. The energy-based transformer "
              "was 3.5x slower and worse on 9 of 10 fields (0.248, focus error 4.6 mm), and the GAN was worse on "
              "all 10.", lead="Results.")
    body(doc, "The decision rule says GO if the ensemble's peak lies within 2 mm of the target (the bowl's "
              "geometric focus) and outside bone; UNSURE, sending the case to k-Wave, if the five networks' peaks "
              "are more than 2 mm apart; and RE-AIM otherwise. Scored against the same rule applied to the k-Wave "
              "field, it was right on 15 of the 19 validation heads it answered (1 UNSURE) and on 4 of 4 test "
              "heads (6 UNSURE). The networks' spread tracked their real focus error only weakly (rank correlation "
              "0.47 on the 10 test heads, p = 0.17). On "
              "every test head the k-Wave peak lies 2 to 19 mm from the geometric focus, so no GO call could be "
              "tested. Dose and bone hot-spot checks are not included.",
         lead="Exp. 2c, From prediction to decision.")
    outcome(doc,
            "The physics-guided network beats both the linear model and the CT-only network on unseen heads. "
            "Achieved: whole-field error 0.222 vs 0.599 and 0.347 (lower on all 10 test fields); median focus "
            "error 1.9 vs 4.0 and 3.6 mm. The decision box agrees with k-Wave on at least 90% of the GO / RE-AIM calls it makes. "
            "Reached 19 of 23 (83%), with 7 heads sent to k-Wave.",
            "The physics input does not help, fails on some heads (Fig. 4 shows one), or the box flags so many "
            "cases UNSURE that it is not useful. Partly seen: 6 of 10 test heads UNSURE, and 83% agreement "
            "against the 90% goal.",
            "Evaluate all 597 test fields at higher resolution; set thresholds on the validation set only; aim at "
            "the actual k-Wave focus rather than the geometric focus; fine-tune on k-Wave runs for heads labelled "
            "UNSURE.")

    # ---- 5. Aim 3
    h1(doc, "5. AIM 3: LIVE GUIDANCE IN 3D SLICER")
    body(doc, "3D Slicer and MATLAB exchange three small files. Slicer sends the pose, target and settings; MATLAB "
              "returns a 45 x 45 x 76 grid of pressure values and the focus metrics (Fig. 5). MATLAB takes 40 to "
              "60 ms per update and Slicer about 45 ms to draw it, which gives about 10 updates per second and a "
              "responsive view. The physics-based skull correction can be swapped for the Exp. 2a network, which "
              "differs by only 0.01 MPa (0.49 vs 0.50 MPa, about 2%) at the demo pose. A second scene shows the "
              "Exp. 2b networks beside k-Wave on any test head.", lead="Approach and results.")
    figure(doc, FIG / "slicer_live.png", "Figure 5. Live view in 3D Slicer (Aim 3).",
           "Slice views through the focus, the cut-open skull and brain, and the 256 elements coloured by firing "
           "delay. The panel holds the pose sliders, the correction switches and the focus metrics sent from "
           "MATLAB to Slicer.", width=2.4)
    outcome(doc,
            "At least 5 updates per second while the user drags the target, with the field and metrics matching "
            "the offline model. Achieved: about 10 per second; turning the correction off reproduces Table 2.",
            "Slow or irregular redraws. Seen: with the window in the background, some redraws took half a second "
            "(about 2 updates per second); the cause still needs investigation.",
            "Run the decision-box network alongside Slicer (about 49 ms per field on the laptop GPU), preview at "
            "lower resolution while dragging, and profile the redraw.")

    # ---- 6. Innovation (team's section from DSP_report (2).docx, with two factual errors fixed:
    # k-Wave is the training target, not an input; results are shown in 3D Slicer, not k-Wave)
    h1(doc, "6. INNOVATION AND NOVELTY")
    body(doc, "This project predicts, in a short time, where focused ultrasound will land after passing through "
              "the skull, and flags when that prediction is unreliable. A 3D network starts from a physics-based delay-and-sum field (plus the CT) and learns only the "
              "difference to k-Wave, and this beat the same network given CT alone. Five networks then label each "
              "prediction GO, RE-AIM or UNSURE, and UNSURE cases go to a full k-Wave simulation. The result is "
              "shown live in 3D Slicer, and the FIR and z-plane analysis explains the beam patterns, nulls and "
              "grating lobes. The novelty is joining physics-based modelling, deep learning and decision making.")

    # ---- 7. Conclusion
    h1(doc, "7. CONCLUSION AND FUTURE DIRECTIONS")
    body(doc, "A simple delay-and-sum model, built on concepts from class (FIR filters, superposition, poles and "
              "zeros, sampling), explains the two main skull effects, a weaker and shifted focus, but on its own it "
              "is not accurate on real skulls. As the input to a 3D network it cut the whole-field error by about a "
              "third and the median focus error by about half compared with CT alone, on a laptop GPU. Larger "
              "architectures did not clearly help, and averaging five networks gave the uncertainty estimate the "
              "decision box uses. Future work: evaluate all 597 TFUScapes test fields at full resolution, and "
              "compare against hydrophone measurements through ex-vivo human skulls [3]. Code: "
              "github.com/myreddyparthiv-code/acoustic-beamforming (no data or weights: licence).")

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

    para(doc, "AI use disclosure. The code, figures and first draft were generated with Claude (Anthropic). The team "
              "rewrote the introduction, problem statement and hypotheses, and Claude corrected typos and checked "
              "every fact and number against the results. All three team members reviewed the final report and "
              "take responsibility for it.",
         size=8.5, italic=True, before=3, after=0)

    doc.save(str(OUT))
    print("Saved", OUT)


if __name__ == "__main__":
    build()
