"""
fus_live.py  -  move the transducer or the target in 3D Slicer and watch MATLAB
recompute the focused-ultrasound field (about ten updates a second).

How to run:
  double-click  start_live.cmd  (in this folder): it starts MATLAB and 3D Slicer together
  or by hand:   in MATLAB run  fus3d_slicer_link   then start
                Slicer.exe --python-script fus_live.py

What you can do:
  * sliders (right-hand panel): transducer azimuth, elevation and distance
  * drag the green "Target" point in any slice view or in the 3D view
  * tick or untick "Skull correction" and watch the focus move off target and weaken
  * tick "AI correction" to let the neural network (matlab/ai_skull_correction.m)
    choose the skull time shifts instead of the ray tracer

Slicer does no physics. Each change is written to slicer/live/request.json;
MATLAB (matlab/fus3d_slicer_link.m) answers with pressure.raw and result.json,
and this script draws the answer. The drawing functions come from fus_scene.py.
"""
import json
import os
import sys
import time

import numpy as np
import vtk
import qt
import ctk
import slicer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)              # so that "import fus_scene" finds the file next to this one
import fus_scene as fs                # noqa: E402  (the import has to come after the line above)

LIVE = os.path.join(HERE, "live")     # the folder both programs read and write
REQUEST = os.path.join(LIVE, "request.json")
RESULT = os.path.join(LIVE, "result.json")
RAW = os.path.join(LIVE, "pressure.raw")
FIGURES = os.path.normpath(os.path.join(HERE, "..", "figures"))


def read_json(path):
    """The file as a dictionary, or None if it is missing or MATLAB is still writing it."""
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):     # not there yet, or only half written: try again on the next tick
        return None


class LivePanel:
    """The control panel, plus everything it has to remember between updates.

    A class bundles data with the functions that use it. `self` is the bundle:
    self.az is the azimuth slider, self.tick() is the function the timer calls.
    """

    def __init__(self):
        os.makedirs(LIVE, exist_ok=True)
        scene = fs.read_scene()       # used for the head, the element positions and a starting pose
        on = scene["cases"][-1]       # [-1] = last item: the corrected case
        self.reference_kpa = on["peak_kPa"]           # fixed colour scale, so a weaker focus really looks weaker

        # Things that never change: the head. Things MATLAB will move: everything else.
        apex = np.array(scene["transducer_to_head"])[:3, 3]    # where the transducer starts (mm)
        self.ct, self.skull, self.brain = fs.show_head(os.path.join(fs.DATA, scene["head_ct"]),
                                                       os.path.join(fs.DATA, scene["head_brain"]), apex)
        self.transducer = fs.show_transducer(scene["elements_local_mm"], scene["transducer_to_head"], on["delays_us"])
        self.target = fs.add_point("Target", scene["target_mm"], fs.GREEN, glyph="Cross2D", size_mm=6.0, label=True, locked=False)
        self.focus = fs.add_point("Focus", on["focus_mm"], fs.RED)
        self.focus_surface = fs.add_model(vtk.vtkPolyData(), "-6 dB focus", fs.RED, opacity=0.6, outline_in_slices=True)
        self.pressure = None          # the pressure volume is created when the first answer arrives

        # Book-keeping for "one question at a time".
        self.waiting_id = None        # id of the request MATLAB has not answered yet (None = free to ask)
        self.changed = True           # something moved since the last request (True at start: ask once)
        self.sent_at = 0.0
        self.last_id = 0
        self.updates = 0

        self.build_panel(scene["pose"])
        fs.arrange_views(scene["target_mm"], apex)
        fs.show_layers(self.ct, None)

        # Dragging the target calls on_target_moved over and over; every slider calls on_change.
        self.target.AddObserver(slicer.vtkMRMLMarkupsNode.PointModifiedEvent, self.on_target_moved)
        self.timer = qt.QTimer()
        self.timer.setInterval(10)                    # milliseconds between calls of self.tick
        self.timer.connect("timeout()", self.tick)
        self.timer.start()
        slicer.app.connect("aboutToQuit()", self.stop)   # closing Slicer tells MATLAB to stop too

    # ---------------------------------------------------------------- panel
    def build_panel(self, pose):
        panel = qt.QWidget()
        form = qt.QFormLayout(panel)
        self.az = self.slider(-180, 180, pose["az_deg"], " deg")
        self.el = self.slider(0, 90, pose["el_deg"], " deg")          # 0 = level with the head centre, 90 = straight above
        self.dist = self.slider(125, 170, pose["dist_mm"], " mm")     # the skull reaches 98 mm from the centre, so no closer than 125
        form.addRow("Azimuth", self.az)
        form.addRow("Elevation", self.el)
        form.addRow("Distance", self.dist)
        self.correct = qt.QCheckBox("Skull correction")
        self.correct.checked = True
        self.correct.connect("toggled(bool)", self.on_change)
        form.addRow(self.correct)
        self.ai = qt.QCheckBox("AI correction (neural network picks the time shifts)")
        self.ai.checked = False
        self.ai.connect("toggled(bool)", self.on_change)
        form.addRow(self.ai)

        # Switches for the two head surfaces in the 3D view. "lambda on: ..." is a
        # one-line function without a name: Qt calls it with True or False when
        # the box is ticked or unticked, and it passes that on to the model.
        show_skull = qt.QCheckBox("Show skull (3D view)")
        show_skull.checked = True
        show_skull.connect("toggled(bool)", lambda on: self.skull.GetDisplayNode().SetVisibility(on))
        form.addRow(show_skull)
        show_brain = qt.QCheckBox("Show brain (3D view)")
        show_brain.checked = True
        show_brain.connect("toggled(bool)", lambda on: self.brain.GetDisplayNode().SetVisibility(on))
        form.addRow(show_brain)

        self.numbers = qt.QLabel("")
        self.numbers.setStyleSheet("font-family: Consolas, monospace;")   # fixed-width font keeps the columns lined up
        form.addRow(self.numbers)
        self.status = qt.QLabel("Waiting for MATLAB ...")
        self.status.setWordWrap(True)
        form.addRow(self.status)

        center = qt.QPushButton("Centre the slice views on the focus")
        center.connect("clicked()", self.center_on_focus)
        form.addRow(center)
        shot = qt.QPushButton("Save a screenshot to figures/slicer_live.png")
        shot.connect("clicked()", self.save_screenshot)
        form.addRow(shot)

        self.dock = qt.QDockWidget("Focused ultrasound: live from MATLAB")
        self.dock.setWidget(panel)
        slicer.util.mainWindow().addDockWidget(qt.Qt.RightDockWidgetArea, self.dock)

    def slider(self, low, high, value, suffix):
        s = ctk.ctkSliderWidget()     # Slicer's slider with a number box next to it
        s.minimum = low
        s.maximum = high
        s.singleStep = 1
        s.decimals = 0
        s.suffix = suffix
        s.value = value
        s.connect("valueChanged(double)", self.on_change)
        return s

    def on_change(self, *unused):     # *unused swallows whatever the slider or the checkbox passes along
        self.changed = True

    def on_target_moved(self, *unused):
        self.changed = True
        # Keep all three slice views cutting through the target. False = move the
        # slice planes only, without re-centring the pictures (that would pull the
        # point out from under the mouse while it is being dragged).
        position = [0.0, 0.0, 0.0]
        self.target.GetNthControlPointPositionWorld(0, position)
        slicer.modules.markups.logic().JumpSlicesToLocation(position[0], position[1], position[2], False)

    # ---------------------------------------------------------------- talking to MATLAB
    def tick(self):
        """Called every 10 ms: pick up the answer if it has arrived, then ask again if something changed."""
        if self.waiting_id is not None:
            result = read_json(RESULT)
            if result is not None and result.get("id") == self.waiting_id:
                self.waiting_id = None
                self.show_result(result)
            else:
                if time.time() - self.sent_at > 3:
                    self.status.setText("Waiting for MATLAB ... (run  fus3d_slicer_link  in MATLAB; its first start takes a minute or two)")
                return                                # still waiting: one question at a time
        if self.changed:
            self.send_request()

    def send_request(self, quit=False):
        position = [0.0, 0.0, 0.0]
        self.target.GetNthControlPointPositionWorld(0, position)    # fills the list with the target's [x, y, z] in mm
        self.last_id = max(self.last_id + 1, int(time.time() * 1000))   # never the same id twice
        request = {"id": self.last_id, "az_deg": self.az.value, "el_deg": self.el.value, "dist_mm": self.dist.value,
                   "target_mm": position, "correct": bool(self.correct.checked), "ai": bool(self.ai.checked), "quit": quit}
        try:
            with open(REQUEST + ".tmp", "w", encoding="utf-8") as f:
                json.dump(request, f)
            os.replace(REQUEST + ".tmp", REQUEST)     # swap the finished file in, in one step
        except OSError:
            return                                    # MATLAB was reading at that instant: the next tick tries again
        self.waiting_id = request["id"]
        self.changed = False
        self.sent_at = time.time()

    def show_result(self, r):
        if not r.get("ok", False):
            self.status.setText("MATLAB could not compute this: " + str(r.get("message", "")))
            return
        nx, ny, nz = r["dims"]
        try:
            kpa = np.fromfile(RAW, dtype="<f4")       # "<f4" = little-endian 4-byte floats, as MATLAB wrote them
        except OSError:
            self.changed = True                       # could not read: ask again
            return
        if kpa.size != nx * ny * nz:
            self.changed = True
            return
        kpa = kpa.reshape(nz, ny, nx)                 # the file runs x fastest; numpy and Slicer index [z][y][x]

        # The grid travels with the transducer, so its place in the head changes every time.
        ijk_to_ras = slicer.util.vtkMatrixFromArray(np.array(r["ijk_to_ras"], dtype=float))
        first = self.pressure is None
        if first:
            self.pressure = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLScalarVolumeNode", "Pressure (kPa), live")
        self.pressure.SetIJKToRASMatrix(ijk_to_ras)
        slicer.util.updateVolumeFromArray(self.pressure, kpa)
        if first:
            self.pressure.CreateDefaultDisplayNodes()
            fs.style_pressure(self.pressure, self.reference_kpa)
            fs.show_layers(self.ct, self.pressure)

        fs.set_transducer(self.transducer, r["transducer_to_head"], r["delays_us"])
        self.focus_surface.SetAndObservePolyData(fs.surface_from_volume(self.pressure, 0.5 * r["peak_kPa"]))
        self.focus.SetNthControlPointPosition(0, r["focus_mm"][0], r["focus_mm"][1], r["focus_mm"][2])

        text = ("Peak pressure  %.2f MPa\n"
                "Target error   %.1f mm\n"
                "Focal size     %.1f x %.1f x %.1f mm (-6 dB)\n"
                "Isppa          %.1f W/cm2    MI %.2f\n"
                "Skull          %.1f mm mean bone, correction %s") % (
            r["peak_kPa"] / 1e3, r["error_mm"], r["lateral_mm"][0], r["lateral_mm"][1], r["axial_mm"],
            r["isppa_W_cm2"], r["mi"], r["bone_mm"],
            "AI network" if r.get("ai") else ("ray-traced" if r["correct"] else "OFF"))
        self.numbers.setText(text)
        fs.set_view_text(text)
        self.updates += 1
        note = "  " + r["message"] if r.get("message") else ""
        self.status.setText("Live: MATLAB took %.0f ms, round trip %.0f ms (update %d).%s" % (
            r["compute_ms"], 1000 * (time.time() - self.sent_at), self.updates, note))
        if first:
            self.center_on_focus()

    # ---------------------------------------------------------------- buttons
    def center_on_focus(self):
        position = [0.0, 0.0, 0.0]
        self.focus.GetNthControlPointPositionWorld(0, position)
        slicer.modules.markups.logic().JumpSlicesToLocation(position[0], position[1], position[2], True)

    def save_screenshot(self, name="slicer_live.png"):
        """Save the whole window (views + this panel) as a picture for the report."""
        if not isinstance(name, str):                 # the button passes True/False here instead of a name
            name = "slicer_live.png"
        os.makedirs(FIGURES, exist_ok=True)
        path = os.path.join(FIGURES, name)
        window = slicer.util.mainWindow()
        try:                                          # hide Slicer's own left-hand panel for a cleaner picture
            module_panel = slicer.util.findChild(window, "PanelDockWidget")
        except RuntimeError:
            module_panel = None
        was_visible = module_panel is not None and module_panel.visible
        if was_visible:
            module_panel.hide()
        slicer.app.processEvents()                    # let the window rearrange itself ...
        slicer.util.forceRenderAllViews()             # ... and redraw before the picture is taken
        saved = window.grab().save(path)
        if was_visible:
            module_panel.show()
        self.status.setText(("Saved " if saved else "Could not save ") + path)

    def stop(self):
        self.timer.stop()
        self.waiting_id = None
        self.send_request(quit=True)


if __name__ == "__main__":
    fus_live_panel = LivePanel()      # kept in a variable so Python does not throw the panel away
