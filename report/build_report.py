"""Builds the example project report (Word .docx) from the figures in ../figures.

Run it from anywhere:   python report/build_report.py
Needs two libraries:    pip install python-docx matplotlib
  python-docx writes Word files: Document() makes an empty one, add_paragraph()/add_table() fill it.
  matplotlib draws the block diagram (Figure 1); every other figure is a PNG MATLAB already saved.

The layout copies the BIOE 5800 example R21 report: US Letter, 0.5 inch margins,
Arial 11, dark-blue headings, figures 7.5 inches wide, shaded tables.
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
FIG = HERE.parent / "figures"               # PNGs written by the MATLAB scripts
OUT = HERE / "TFUS_beamforming_example_report.docx"
BLUE = RGBColor(0x1F, 0x4E, 0x79)


# ---------------------------------------------------------------- Figure 1
def draw_block_diagram(path):
    """Boxes and arrows for the processing chain. Colours group the three aims."""
    fig, ax = plt.subplots(figsize=(11, 3.3))
    ax.set_xlim(0, 11); ax.set_ylim(0, 3.3); ax.axis("off")

    def box(x, y, w, h, text, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.08",
                                    facecolor=color, edgecolor="#333333", linewidth=1))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.6)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color="#333333", lw=1.2))

    a1, a2, a3, grey = "#DCE9F5", "#FBE3CF", "#DDEFD9", "#EEEEEE"
    box(0.1, 2.0, 1.6, 0.9, "Inputs\ntransducer pose\ntarget point", grey)
    box(2.1, 2.0, 1.8, 0.9, "Skull rays\nbone length per element\ntime shift, loss", a1)
    box(4.3, 2.0, 1.8, 0.9, "Focusing law\n256 firing delays\n(delay-and-sum)", a1)
    box(6.5, 2.0, 1.8, 0.9, "Superposition\np = E w\nfield in the brain", a1)
    box(8.7, 2.0, 2.1, 0.9, "Metrics\npeak, target error,\n-6 dB size, Isppa, MI", a1)
    for x in (1.7, 3.9, 6.1, 8.3):
        arrow(x, 2.45, x + 0.4, 2.45)

    box(2.1, 0.3, 2.9, 1.0, "z-plane view (Aim 2)\narray zeros = beam nulls\nfilter poles and zeros\ndelay rounding to a clock", a2)
    box(5.6, 0.3, 2.4, 1.0, "Validation\nO'Neil bowl solution\n10 PASS/FAIL checks", grey)
    box(8.7, 0.3, 2.1, 1.0, "3D Slicer (Aim 3)\nlive field, sliders,\ndraggable target", a3)
    arrow(5.2, 2.0, 3.9, 1.3)       # focusing law -> z-plane view
    arrow(7.4, 2.0, 6.9, 1.3)       # field -> validation
    arrow(9.75, 2.0, 9.75, 1.3)     # metrics -> Slicer
    ax.text(0.1, 3.08, "3D focused-ultrasound model in MATLAB (Aim 1)", fontsize=9.5, fontweight="bold")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- Word helpers
def shade(cell, hex_fill):
    """Background colour of a table cell (python-docx has no direct method, so add the XML tag)."""
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), hex_fill)
    tc_pr.append(shd)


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
    page_number_footer(sec)

    para(doc, "Focusing Ultrasound Through the Skull: A Delay-and-Sum Beamforming Model "
              "with a z-Plane Analysis and Live Guidance in 3D Slicer",
         size=13, bold=True, color=BLUE, align=WD_ALIGN_PARAGRAPH.CENTER, after=1.5)
    para(doc, "Example R21-style project report for BIOE 5800 Signals and Systems for Biomedical Engineers, "
              "Northeastern University. Team: Parthiv Myreddy, [add teammate names]. Every result below comes "
              "from the simulation code in this repository. Nothing here is a measurement.",
         size=9, italic=True, align=WD_ALIGN_PARAGRAPH.CENTER, after=2)

    # ---- 1
    h1(doc, "1. SPECIFIC AIMS (Introduction and Hypothesis)")
    body(doc, "Transcranial focused ultrasound (tFUS) concentrates sound on a spot a few millimetres wide inside "
              "the brain without opening the skull. The skull is the obstacle. Bone carries sound almost twice "
              "as fast as soft tissue and its thickness changes from place to place, so the waves from different "
              "parts of a transducer arrive at the target out of step. The focus moves and weakens [1,2]. "
              "Full-wave solvers predict this well [1,3] but need minutes to hours per case, which is too slow "
              "to use while a transducer is being positioned [4].")
    body(doc, "A phased-array transducer is a spatial filter, and the tools of this course describe it directly. "
              "Each element is delayed so its wave reaches the target together with the others. That is "
              "delay-and-sum beamforming [5], the same operation we first built for a four-microphone array, "
              "run in transmit. A delay is the system z^(-D), an array is a polynomial in z, and the whole "
              "field is a linear superposition. This project asks how far that linear-systems description "
              "goes: can it predict the skull's effect, correct it, and run fast enough to watch live? "
              "The parts fit together as in Fig. 1.")
    boxed(doc, "Central hypothesis.",
          "A linear delay-and-sum model, in which the skull only shifts the arrival time and lowers the amplitude "
          "of each element's wave, is enough to (i) reproduce the known field of a focused bowl, (ii) explain "
          "why an uneven skull moves and weakens the focus, and (iii) put the focus back by adding one time "
          "shift per element. Because the model is linear, the field for any pose and target is a single "
          "matrix product, fast enough for live display.")
    body(doc, "Build and validate a 3D transmit beamforming model of a 256-element array focused through a "
              "skull of real shape. Result: the model matches O'Neil's solution for a focused bowl and passes "
              "10 of 10 checks. Skull correction cuts the targeting error from 1.05 mm to 0.25 mm and raises "
              "the peak pressure from 0.47 to 0.60 MPa.", lead="Aim 1.")
    body(doc, "Describe the same systems in the z-plane. Result: array nulls are zeros on the unit circle, "
              "grating lobes are the visible arc wrapping past one turn, and rounding the firing delays to a "
              "clock of rate fs leaves sinc(f0/fs) of the focal pressure, which the 3D model confirms within "
              "one percentage point for clocks of 1.5 MHz and faster.", lead="Aim 2.")
    body(doc, "Show the field in 3D Slicer while MATLAB recomputes it. Result: about 13 updates per second "
              "on a laptop, with sliders for the transducer pose, a draggable target and a switch for skull "
              "correction.", lead="Aim 3.")
    body(doc, "The project gives an open, checked teaching model that links pole-zero analysis to a real "
              "biomedical device, and a working link between MATLAB and a surgical-navigation viewer that a "
              "more exact solver can be plugged into later.", lead="Expected impact.")

    # ---- 2
    h1(doc, "2. BACKGROUND AND SIGNIFICANCE")
    h2(doc, "2.1 Focused ultrasound as a beamforming problem")
    body(doc, "An element at distance d from the target contributes a wave that arrives d/c seconds after it "
              "fires. Firing the farthest element first and delaying element n by tau_n = (d_max - d_n)/c makes "
              "all arrivals coincide. For a single frequency a delay of tau is a phase of -2*pi*f0*tau, so the "
              "array output is a sum of phasors, and for equally spaced elements that sum is the polynomial "
              "1 + z + ... + z^(N-1) evaluated on the unit circle. Spacing the elements more than half a "
              "wavelength apart aliases the pattern in angle, exactly as sampling too slowly aliases a signal "
              "in frequency [5,6]. A continuous spherical bowl is the limiting case, and O'Neil solved its "
              "on-axis field in closed form in 1949 [7].")
    h2(doc, "2.2 Prior work and its limits")
    body(doc, "An international benchmark compared eleven transcranial solvers on nine test cases and found "
              "median differences below 10% in focal pressure and 1 mm in focal position [1]. Against "
              "hydrophone measurements through four human skulls, k-Wave [8] was off by 15% in peak pressure "
              "and 2.7 mm in focus position on average [3]. Methods are reviewed in [2]. These solvers are "
              "accurate but slow. Park and colleagues trained a 3D conditional GAN on k-Wave output and "
              "displayed its predictions in 3D Slicer [9] at 5 Hz [4]. That work shows live guidance is "
              "possible, but a neural network hides the signal-processing reasons for what it predicts. "
              "Our model sits at the other end: far simpler physics, every step visible.")
    h2(doc, "2.3 Significance")
    body(doc, "The project (i) shows which parts of skull aberration a first-order linear model already "
              "explains, (ii) turns three course ideas (delay, pole-zero plots, sampling) into design rules "
              "for a transducer, and (iii) provides a tested MATLAB-to-Slicer link whose physics module can "
              "be swapped for a full-wave or learned solver.")

    # ---- 3
    h1(doc, "3. INNOVATION")
    for lead, text in [
        ("Superposition as the speed-up.", "The pressure grid is fixed to the transducer, so the contribution "
         "of each element to each grid point never changes. It is stored once as a matrix E (153,900 points by "
         "256 elements) and every update is p = E w. No network and no training data are needed."),
        ("One model, checked against known answers.", "The script verify_fus3d.m compares the code with results "
         "known in advance and prints PASS or FAIL, so a later change that breaks the physics is caught."),
        ("The z-plane as a design tool.", "Beam nulls, grating lobes, filter delay and clock resolution are all "
         "read off pole-zero plots and then confirmed by the 3D simulation."),
        ("No extension needed.", "MATLAB and 3D Slicer exchange three plain files. The usual MatlabBridge "
         "extension had no build for Slicer 5.12 when this was written."),
    ]:
        p = para(doc, text, align=WD_ALIGN_PARAGRAPH.JUSTIFY, after=1, lead=lead)
        p.style = doc.styles["List Bullet"]

    # ---- 4
    h1(doc, "4. APPROACH")
    figure(doc, fig1, "Figure 1. System block diagram.",
           "The MATLAB model (blue, Aim 1) turns a transducer pose and a target into firing delays, a pressure "
           "field and focus metrics. The z-plane script (orange, Aim 2) analyses the same delays and filters. "
           "3D Slicer (green, Aim 3) displays the field and sends back new poses and targets.")
    h2(doc, "4.1 Model, parameters and rigor")
    body(doc, "The transducer is a spherical bowl with a 150 mm radius of curvature and a 180 mm aperture, "
              "carrying 256 point-source elements driven at 500 kHz (wavelength 3 mm). The elements lie on a "
              "sunflower spiral. The head is the skull of the transcranial benchmark [1]: its inner and outer "
              "bone surfaces, published as meshes, were turned into a grid of 1 mm cubes that stores the bone "
              "fraction of each cube. The bone is 5 to 9 mm thick where the beam crosses it and is filled with "
              "one material, the benchmark's cortical bone: 2800 m/s, 1850 kg/m^3 and 4 dB/cm. For each "
              "element the code traces a straight ray to the target, measures the bone it crosses, and converts "
              "that to a time shift and an amplitude loss.", lead="Model.")
    body(doc, "The array is scaled to give 1 MPa at its geometric focus in water, as a tank calibration would. "
              "Pressures, Isppa and mechanical index are therefore comparisons between cases, not predictions "
              "for a real device.", lead="Calibration.")
    body(doc, "All code is in the project repository. The three analysis scripts were re-run from a fresh "
              "MATLAB session and gave the numbers reported here. MATLAB's code analyzer reports no messages "
              "for the 13 new MATLAB files.", lead="Rigor and reproducibility.")

    h2(doc, "4.2 Aim 1: 3D delay-and-sum model and skull correction")
    body(doc, "Before the skull results can be trusted, the model without a skull has to reproduce a field "
              "whose answer is known.", lead="Rationale.")
    body(doc, "With all delays zero, the 256-element model was compared with O'Neil's solution for a "
              "continuous bowl of the same shape (Fig. 2). The -6 dB focal length is 18.06 mm in both. The peak "
              "sits 0.37 mm before the geometric focus in both. The lateral width is 3.45 mm against 3.53 mm "
              "from the shallow-bowl approximation. The bone the model finds on nine test lines was compared "
              "with the bone measured directly on the skull meshes: the difference is 0.11 mm on average (rms) "
              "and 0.27 mm at worst, which is 15 degrees of phase and the cost of using 1 mm cubes. Other "
              "checks compare ray-traced bone lengths with a brute-force count (largest difference 0.006 mm), "
              "confirm that all 256 waves arrive together under the focusing law, and confirm that the fast "
              "matrix product agrees with the direct sum to 6 parts in 10 million.", lead="Exp. 1a, Validation.")
    figure(doc, FIG / "verify_fus3d.png", "Figure 2. Validation without a skull.",
           "(A) Pressure along the beam axis and (B) across the beam at the focus. Grey: O'Neil's solution for a "
           "continuous bowl [7]. Blue: the 256-element model. Both are normalised to their peak.", width=6.0)
    body(doc, "The transducer was placed at azimuth 20 degrees, elevation 35 degrees and 145 mm from the head "
              "centre, aimed at a target 10, 10 and 15 mm off centre. Three cases were run on a 1 mm grid: no "
              "skull, skull with the plain focusing law, and skull with each element's time shift added to "
              "its delay (Fig. 3, Table 1).", lead="Exp. 1b, Skull aberration and correction.")
    figure(doc, FIG / "fus3d_field.png", "Figure 3. Pressure field through the skull.",
           "(A) Plain focusing law. (B) With skull correction. Columns are three slices through the target and a "
           "3D view of the 256 elements. Colour is pressure in dB relative to the corrected peak. The cross "
           "marks the target and the star the actual focus. White lines are the bone surfaces.")
    para(doc, "Table 1. Focus metrics for the three cases (1 mm grid).", size=9.5, bold=True, before=2, after=1)
    table(doc, [
        ["Case", "Peak (MPa)", "Target error (mm)", "-6 dB focus (mm)", "Focal volume (mm^3)", "Isppa (W/cm^2)", "MI"],
        ["No skull", "1.17", "0.25", "3.0 x 3.0 x 13.4", "62.7", "45.3", "1.65"],
        ["Skull, no correction", "0.47", "1.05", "3.2 x 3.4 x 13.8", "77.1", "7.3", "0.66"],
        ["Skull, corrected", "0.60", "0.25", "3.0 x 3.0 x 13.4", "63.0", "12.1", "0.85"],
    ], [1.6, 0.8, 1.1, 1.3, 1.1, 1.0, 0.6])
    body(doc, "The uneven bone spreads the element phases over 271 degrees. Left alone, this moves the focus "
              "1.05 mm, enlarges its volume by about a fifth and cuts the peak to 0.47 MPa. Correction restores "
              "the position and size and raises the peak to 0.60 MPa, which equals the sum of the element "
              "amplitudes, so no timing change could do better. The remaining gap to 1.17 MPa is energy "
              "reflected or absorbed by bone. A regular grid of elements at the same 10 mm spacing gives "
              "grating lobes only 4.9 dB below the focus. The spiral keeps everything more than 10 mm from "
              "the focus below -19.6 dB.", lead="Analysis and outcome.")

    para(doc, "Box 1. Core equations of the model.", size=9.5, bold=True, before=2, after=1)
    eq = doc.add_table(rows=5, cols=2); eq.style = "Table Grid"
    for i, (name, formula) in enumerate([
        ("Focusing law", "tau_n = max_m(t_m) - t_n,   t_n = d_n/c + dt_n   (dt_n is left out when correction is off)"),
        ("Skull phase screen", "dt_n = L_n (1/c_bone - 1/c),   a_n = T 10^(-alpha L_n / 20),   T = 4 Z1 Z2 / (Z1 + Z2)^2 = 0.70"),
        ("Field (superposition)", "p(x) = s SUM_n w_n exp(-j k r_n(x)) / r_n(x),   w_n = a_n exp(-j 2 pi f0 (tau_n + dt_n)),   or p = E w"),
        ("Array polynomial", "A(z) = 1 + z + ... + z^(N-1),   z = exp(j psi),   psi = 2 pi (d/lambda)(sin theta - sin theta0)"),
        ("Delay rounding", "p_rounded / p_exact = sinc(f0 / fs) for firing delays rounded to a clock of rate fs"),
    ]):
        for j, text in enumerate((name, formula)):
            c = eq.cell(i, j); c.width = Inches((2.0, 5.5)[j]); c.text = ""
            r = c.paragraphs[0].add_run(text); r.font.size = Pt(9); r.bold = (j == 0)
        shade(eq.cell(i, 0), "DCE9F5")
    doc.add_paragraph().paragraph_format.space_after = Pt(0)

    h2(doc, "4.3 Aim 2: The z-plane view")
    body(doc, "Pole-zero plots answer design questions about an array without running a field simulation.",
         lead="Rationale.")
    body(doc, "An 8-element array at half-wavelength spacing has zeros at the 8th roots of one except z = 1, "
              "and each is a null of the beam pattern (Fig. 4A). Real angles cover an arc of 2d/lambda turns "
              "of the unit circle. At a spacing of two wavelengths the arc is four turns long and passes z = 1 "
              "again, which is a grating lobe (Fig. 4B). Chebyshev weights move the zeros to hold every "
              "sidelobe at -30 dB (Fig. 4C). Our four-microphone array reaches only 0.14 of a turn at 600 Hz, "
              "never gets to a zero, and so takes just 1.4 dB off an interferer at -40 degrees (Fig. 4D).",
         lead="Exp. 2a, Arrays as polynomials.")
    figure(doc, FIG / "dsp_zplane_array.png", "Figure 4. Arrays in the z-plane.",
           "Top: zeros (circles) and the visible arc (thick line) for four arrays. The star is the steering "
           "direction, z = 1. Bottom: the matching beam patterns. (A) 8 elements at half-wavelength spacing. "
           "(B) Spacing of two wavelengths. (C) Chebyshev weights. (D) The four-microphone array of the first "
           "part of the project at 1 kHz and 600 Hz.", width=6.6)
    body(doc, "At a 5 MHz sampling rate, a Butterworth band-pass around 500 kHz has poles at radius 0.905 to "
              "0.925 and delays a burst by 11 samples, with the delay changing across the band. A 61-tap FIR "
              "has zeros only and delays every frequency by exactly 30 samples. One sample is 36 degrees of "
              "phase at 500 kHz, so every channel of a beamformer must use the same filter. On a noisy test "
              "burst the signal-to-noise ratio rose from -8.5 dB to 11.1 dB (IIR) and 12.4 dB (FIR).",
         lead="Exp. 2b, Filters.")
    body(doc, "Hardware can only wait whole clock ticks. Rounding the 256 delays in the 3D model left 0.601, "
              "0.900 and 0.996 of the exact focal pressure at 1, 2 and 10 MHz clocks. The rule sinc(f0/fs) "
              "predicts 0.637, 0.900 and 0.996. The rule assumes rounding errors spread evenly, which is "
              "poorest at 1 MHz with only two ticks per cycle. A clock of 10 MHz, twenty times the carrier, "
              "is enough.",
         lead="Exp. 2c, Delay rounding.")

    h2(doc, "4.4 Aim 3: Live guidance in 3D Slicer")
    body(doc, "A prediction is only useful during positioning if it follows the operator's hand.", lead="Rationale.")
    body(doc, "MATLAB writes the head and pressure fields as NRRD volumes, and a short Python script "
              "builds the scene in 3D Slicer: slice views, the skull and brain surfaces, the elements coloured by firing "
              "delay, and the -6 dB focal spot. In the live demo Slicer writes a small request file with the "
              "pose, target and correction setting. MATLAB answers with a pressure grid of 45 x 45 x 76 points "
              "and the metrics (Fig. 5). Slicer asks one question at a time, so the two programs cannot get "
              "out of step.", lead="Exp. 3a, The link.")
    figure(doc, FIG / "slicer_live.png", "Figure 5. Live view in 3D Slicer.",
           "Three slice views through the focus and a 3D view of the skull (with a window cut into the drawing), "
           "the brain and the 256 elements, coloured by firing delay. The panel on the right holds the pose sliders, the correction switch and the numbers "
           "MATLAB returns.", width=6.3)
    body(doc, "While a slider was dragged, Slicer displayed 69 new fields in 5.4 s, about 13 per second. "
              "MATLAB needs 45 to 85 ms per answer. Switching correction off in the live view reproduces "
              "Table 1: 0.47 MPa and 1.1 mm of error. Both launchers were also tested from a folder whose "
              "name contains spaces, and MATLAB shuts down within 3 s of Slicer closing.",
         lead="Exp. 3b, Speed and behaviour.")

    h2(doc, "4.5 Limitations and how each was handled")
    table(doc, [
        ["Limitation of the model", "Effect on the results", "What was done, or what would fix it"],
        ["Skull is a phase screen: straight rays, no refraction, reverberation or shear waves",
         "Correction looks better than it would in a real skull, most of all at steep angles",
         "Stated with every result. A full-wave solver such as k-Wave [8] is the replacement."],
        ["Elements are point sources that radiate equally in all directions",
         "Steering far off axis looks easier than it is",
         "Demo target kept within about 20 mm of the head centre"],
        ["Brain is lossless and has the sound speed of water",
         "Absolute pressures are too high",
         "Results reported as comparisons between cases"],
        ["Skull has a real shape but one uniform bone material, on 1 mm cubes",
         "No effect of dense and spongy bone layers; bone lengths are good to about 0.3 mm",
         "Shape and bone values taken from the benchmark [1]. Bone density from CT is the next step."],
        ["Pressure scale set by a 1 MPa calibration",
         "Isppa and MI are not device predictions",
         "Said in Section 4.1 and under Table 1"],
        ["Live grid is 1 x 1 x 2 mm and travels with the transducer",
         "Fine detail far from the beam is not shown",
         "Metrics are computed from the exact sum, not from the display grid"],
    ], [2.5, 2.3, 2.7])

    h2(doc, "4.6 Summary: from predictions to results")
    table(doc, [
        ["Prediction (from hypothesis)", "Test", "Result"],
        ["P1. The model reproduces a focused bowl", "Compare with O'Neil's solution (Fig. 2)",
         "Supported: focal length 18.06 mm in both, width 3.45 against 3.53 mm"],
        ["P2. An uneven skull moves and weakens the focus", "Plain focusing law through the skull",
         "Supported: 1.05 mm error, peak falls from 1.17 to 0.47 MPa"],
        ["P3. One time shift per element restores the focus", "Add the skull time shift to each delay",
         "Supported: 0.25 mm error, 0.60 MPa, equal to the sum of element amplitudes"],
        ["P4. Delay rounding follows sinc(f0/fs)", "Round 256 delays at 13 clock rates",
         "Supported within 0.01 from 1.5 MHz up (0.900 against 0.900 at 2 MHz); 0.04 low at 1 MHz"],
        ["P5. Superposition is fast enough for live display", "Time updates while dragging a slider",
         "Supported: about 13 updates per second"],
    ], [2.5, 2.3, 2.7], header_fill="A0522D", band_fill="FBF1E8")

    # ---- 5
    h1(doc, "5. DISCUSSION")
    body(doc, "A model with one time shift and one loss factor per element was enough to show the two "
              "effects that matter most in transcranial focusing, displacement and loss of pressure, and to "
              "undo the first of them. The corrected peak equals the sum of the element amplitudes, so within "
              "this model timing has done all it can. What is still missing is energy the bone removed.",
         lead="What the results mean.")
    body(doc, "The agreement with O'Neil's solution says the free-field part is right. It says nothing about "
              "the skull part, which has no analytic answer to check against. The benchmark [1] and the "
              "measurements in [3] suggest that even full-wave solvers disagree with experiment by 15% in "
              "pressure and a few millimetres in position, so the 0.25 mm error reported here is the error "
              "of the model against itself and should not be read as an achievable accuracy.",
         lead="How far to trust it.")
    body(doc, "The z-plane work gave rules that held up in simulation. Zeros predict nulls. The visible arc "
              "predicts grating lobes, and the spiral layout removes them where a grid cannot. The sinc rule "
              "sets the clock rate. The four-microphone result is a useful negative: an array much shorter "
              "than a wavelength cannot place a null on an interferer, whatever the processing.",
         lead="Signals and systems lessons.")
    body(doc, "A full-wave solver was not used for the live display because it cannot answer in a tenth of "
              "a second. A neural network trained on such a solver [4] can, but needs a large training set "
              "and hides the physics. The linear model was chosen because every number it gives can be "
              "traced to a delay or a path length.", lead="Alternatives considered.")
    body(doc, "The natural next steps are bone density taken from CT, k-Wave runs to measure how wrong the "
              "phase-screen model is, and then a faster stand-in for k-Wave sent through the same Slicer "
              "link. None of these is implemented.", lead="Next steps.")
    body(doc, "Code, figures and this report's build script are in the repository "
              "github.com/myreddyparthiv-code/acoustic-beamforming. Running verify_fus3d, focused_ultrasound_3d "
              "and dsp_zplane_analysis in MATLAB regenerates every figure and number above.",
         lead="Code availability.")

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
    ]:
        para(doc, ref, size=8.5, after=0)

    para(doc, "AI use disclosure. The simulation code, the figures and the first draft of this report were "
              "produced with Claude (Anthropic). [Team: state here what you checked, changed and rewrote.]",
         size=8.5, italic=True, before=6, after=0)

    doc.save(str(OUT))
    print("Saved", OUT)


if __name__ == "__main__":
    build()
