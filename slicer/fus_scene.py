"""
fus_scene.py  -  show the MATLAB focused-ultrasound results inside 3D Slicer.

What you get:
  * slice views: the head phantom in grey with the pressure field drawn over it in colour
  * 3D view: a see-through skull, the 256 transducer elements (coloured by their
    firing delay), and the -6 dB focal spot with and without skull correction
  * points: green = planned target, red = corrected focus, yellow = uncorrected focus

How to run:
  double-click  open_in_slicer.cmd  (in this folder)
  or:  Slicer.exe --python-script fus_scene.py
First run matlab/focused_ultrasound_3d.m once; it writes the files in slicer/data/.

Nothing is computed here. Every number comes from MATLAB through
slicer/data/scene.json. This file only draws. fus_live.py reuses its functions.

New to Python? Three things used below:
  def name(...):   defines a function (MATLAB: function ... end)
  import x         loads a library (slicer, vtk and numpy come with 3D Slicer, nothing to install)
  {"a": 1}         a dictionary: values looked up by name, like a MATLAB struct
"""
import json
import os

import numpy as np
import vtk
import slicer

HERE = os.path.dirname(os.path.abspath(__file__))     # the folder this file is in
DATA = os.path.join(HERE, "data")                     # where MATLAB put the volumes and scene.json

# Colours as (red, green, blue), each from 0 to 1.
GREEN = (0.1, 0.9, 0.2)
RED = (1.0, 0.15, 0.1)
YELLOW = (1.0, 0.85, 0.1)
BONE = (0.9, 0.87, 0.78)

HIDE_BELOW = 0.15          # pressure below 15 % of the reference peak is not drawn, so the anatomy stays visible


def read_scene():
    """Read slicer/data/scene.json (written by matlab/focused_ultrasound_3d.m) into a dictionary."""
    path = os.path.join(DATA, "scene.json")
    if not os.path.exists(path):
        raise FileNotFoundError(
            "slicer/data/scene.json is missing. Run matlab/focused_ultrasound_3d.m once to create it.")
    with open(path, encoding="utf-8") as f:           # "with" closes the file again when the block ends
        return json.load(f)


def surface_from_volume(volume_node, level, smooth=False):
    """The surface where the volume's value equals `level` (MATLAB calls this an isosurface).

    VTK traces the surface in voxel units (i, j, k). The volume's own IJK-to-RAS
    matrix then moves it into head millimetres. RAS = right, anterior, superior:
    Slicer's name for our x, y, z.
    """
    tracer = vtk.vtkFlyingEdges3D()                   # a fast version of "marching cubes"
    tracer.SetInputData(volume_node.GetImageData())
    tracer.SetValue(0, level)
    tracer.ComputeScalarsOff()                        # the surface gets one plain colour, so no per-point values are needed

    matrix = vtk.vtkMatrix4x4()
    volume_node.GetIJKToRASMatrix(matrix)
    to_mm = vtk.vtkTransform()
    to_mm.SetMatrix(matrix)
    mover = vtk.vtkTransformPolyDataFilter()
    mover.SetTransform(to_mm)
    mover.SetInputConnection(tracer.GetOutputPort())  # VTK filters are chained output -> input like this
    last = mover

    if smooth:                                        # a blocky 0/1000 "CT" gives a staircase surface; this rounds it off
        smoother = vtk.vtkWindowedSincPolyDataFilter()
        smoother.SetInputConnection(last.GetOutputPort())
        smoother.SetNumberOfIterations(30)
        smoother.SetPassBand(0.05)
        last = smoother

    normals = vtk.vtkPolyDataNormals()                # surface normals make the shading smooth
    normals.SetInputConnection(last.GetOutputPort())
    normals.Update()                                  # nothing runs until Update() is called
    return normals.GetOutput()


def add_model(polydata, name, color, opacity=1.0, outline_in_slices=False):
    """Put a surface in the scene and return its node (Slicer's word for a scene object)."""
    model = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLModelNode", name)
    model.SetAndObservePolyData(polydata)
    model.CreateDefaultDisplayNodes()
    display = model.GetDisplayNode()
    display.SetScalarVisibility(False)                # one plain colour
    display.SetColor(*color)                          # *color unpacks (r, g, b) into three separate inputs
    display.SetOpacity(opacity)
    display.SetVisibility2D(outline_in_slices)        # also draw where the surface cuts each slice view
    display.SetSliceIntersectionThickness(2)
    return model


def add_point(name, position_mm, color, glyph="Circle2D", size_mm=4.0, label=False, locked=True):
    """A marker at one position. locked=False lets you drag it with the mouse.

    The target is drawn as a cross and each focus as a ring: a ring sitting
    on the cross means the focus is on target.
    """
    node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode", name)
    node.AddControlPoint(vtk.vtkVector3d(*position_mm))
    node.SetNthControlPointLabel(0, name)
    node.SetLocked(locked)
    display = node.GetDisplayNode()
    display.SetSelectedColor(*color)
    display.SetColor(*color)
    display.SetGlyphTypeFromString(glyph)
    display.SetUseGlyphScale(False)                   # size in millimetres rather than "percent of the window"
    display.SetGlyphSize(size_mm)
    display.SetTextScale(2.5)
    display.SetPointLabelsVisibility(label)
    display.SetOccludedVisibility(True)               # stay visible through the skull and the focus surface
    display.SetOccludedOpacity(0.8)
    display.SetSliceProjection(True)                  # still drawn in a slice view when it lies a little off that slice
    return node


def show_head(ct_path):
    """Load the phantom and draw its bone as a see-through surface. Returns (volume, skull model)."""
    ct = slicer.util.loadVolume(ct_path, {"show": False})
    ct.SetName("Head phantom")
    ct.CreateDefaultDisplayNodes()
    display = ct.GetDisplayNode()
    display.SetAutoWindowLevel(False)
    display.SetWindowLevelMinMax(-20, 200)            # grey scale: water 0 nearly black, brain 40 dark grey, bone 1000 white
    skull = add_model(surface_from_volume(ct, 500, smooth=True), "Skull", BONE, opacity=0.12)
    return ct, skull


def show_transducer(elements_local_mm, transducer_to_head, delays_us):
    """Draw the elements as small balls coloured by firing delay.

    The balls are stored in the transducer's own frame. A transform node places
    them on the head, so moving the transducer later means changing one matrix.
    Returns a dictionary with the pieces that set_transducer() updates.
    """
    transform = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLLinearTransformNode", "TransducerToHead")

    points = vtk.vtkPoints()
    for x, y, z in elements_local_mm:
        points.InsertNextPoint(x, y, z)
    delays = vtk.vtkDoubleArray()                     # one number per element; VTK colours the balls with it
    delays.SetName("Firing delay (us)")
    delays.SetNumberOfValues(len(elements_local_mm))
    cloud = vtk.vtkPolyData()
    cloud.SetPoints(points)
    cloud.GetPointData().SetScalars(delays)

    ball = vtk.vtkSphereSource()
    ball.SetRadius(1.6)
    ball.SetThetaResolution(10)
    ball.SetPhiResolution(10)
    glyph = vtk.vtkGlyph3D()                          # copies the ball to every point of the cloud
    glyph.SetInputData(cloud)
    glyph.SetSourceConnection(ball.GetOutputPort())
    glyph.SetScaleModeToDataScalingOff()              # every ball the same size ...
    glyph.SetColorModeToColorByScalar()               # ... but coloured by its firing delay

    model = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLModelNode", "Transducer elements")
    model.SetPolyDataConnection(glyph.GetOutputPort())
    model.CreateDefaultDisplayNodes()
    display = model.GetDisplayNode()
    display.SetActiveScalarName("Firing delay (us)")
    display.SetAndObserveColorNodeID(slicer.mrmlScene.GetFirstNodeByName("Viridis").GetID())
    display.SetScalarRangeFlag(slicer.vtkMRMLDisplayNode.UseManualScalarRange)   # set_transducer sets the range itself
    display.SetScalarVisibility(True)
    model.SetAndObserveTransformNodeID(transform.GetID())

    parts = {"transform": transform, "model": model, "cloud": cloud, "delays": delays}
    set_transducer(parts, transducer_to_head, delays_us)
    return parts


def set_transducer(parts, transducer_to_head, delays_us):
    """Move the transducer (4x4 matrix, mm) and recolour its elements (firing delays in microseconds).

    Dark purple = fires first (the element farthest from the target), yellow = fires last.
    """
    slicer.util.updateTransformMatrixFromArray(parts["transform"], np.array(transducer_to_head, dtype=float))
    for i, value in enumerate(delays_us):             # enumerate gives the position i along with each value
        parts["delays"].SetValue(i, value)
    parts["delays"].Modified()                        # tell VTK the numbers changed, so it redraws
    parts["cloud"].Modified()
    parts["model"].GetDisplayNode().SetScalarRange(0.0, max(max(delays_us), 1e-6))   # colour scale: 0 to the longest delay


def style_pressure(volume_node, reference_kpa):
    """Colour scale for a pressure volume: 0 to reference_kpa, weakest part hidden."""
    display = volume_node.GetDisplayNode()
    display.SetAndObserveColorNodeID(slicer.mrmlScene.GetFirstNodeByName("ColdToHotRainbow").GetID())   # blue = weak, red = strong
    display.SetAutoWindowLevel(False)
    display.SetWindowLevelMinMax(0.0, reference_kpa)
    display.SetThreshold(HIDE_BELOW * reference_kpa, 1e9)
    display.SetApplyThreshold(True)


def show_layers(background, foreground):
    """Grey phantom underneath, coloured pressure on top, in all three slice views."""
    slicer.util.setSliceViewerLayers(background=background, foreground=foreground, foregroundOpacity=0.9)


def set_view_text(text):
    """Write text in the bottom-left corner of the 3D view (it then also appears in screenshots)."""
    view = slicer.app.layoutManager().threeDWidget(0).threeDView()
    corner = view.cornerAnnotation()
    corner.SetText(vtk.vtkCornerAnnotation.LowerLeft, text)
    corner.GetTextProperty().SetColor(1, 1, 1)
    view.scheduleRender()


def arrange_views(center_mm, apex_mm, width_mm=165.0):
    """Four-up layout, slices through center_mm showing about width_mm, and a 3D camera
    that sees the transducer and the focus side-on."""
    layout = slicer.app.layoutManager()
    layout.setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutFourUpView)
    slicer.app.processEvents()                        # let the window finish rearranging before measuring the views
    slicer.util.resetSliceViews()
    for name in ("Red", "Green", "Yellow"):           # Slicer's names for the axial, coronal and sagittal views
        slice_node = layout.sliceWidget(name).mrmlSliceNode()
        fov = slice_node.GetFieldOfView()             # (width, height, depth) of the view in mm
        zoom = width_mm / min(fov[0], fov[1])
        slice_node.SetFieldOfView(fov[0] * zoom, fov[1] * zoom, fov[2])
    slicer.modules.markups.logic().JumpSlicesToLocation(center_mm[0], center_mm[1], center_mm[2], True)

    view_node = layout.threeDWidget(0).mrmlViewNode()
    view_node.SetBoxVisible(False)
    view_node.SetAxisLabelsVisible(False)
    view_node.SetBackgroundColor(0, 0, 0)
    view_node.SetBackgroundColor2(0, 0, 0)
    view_node.SetUseDepthPeeling(True)                # draws overlapping see-through surfaces correctly

    apex = np.array(apex_mm, dtype=float)
    toward = apex / np.linalg.norm(apex)              # unit vector from the head centre to the transducer
    up = np.array([0.0, 0.0, 1.0])
    side = np.cross(up, toward)
    if np.linalg.norm(side) < 1e-6:                   # transducer straight above the head: any sideways direction will do
        side = np.array([1.0, 0.0, 0.0])
    side = side / np.linalg.norm(side)
    eye = 400.0 * (0.80 * side + 0.45 * toward + 0.35 * up)
    camera = slicer.modules.cameras.logic().GetViewActiveCameraNode(view_node)
    camera.SetFocalPoint(*(0.4 * apex))
    camera.SetPosition(*eye)
    camera.SetViewUp(0, 0, 1)
    camera.ResetClippingRange()


def describe(case, colour_word):
    """Two short lines of numbers for a case from scene.json."""
    return "%s (%s):\n   %.2f MPa, %.1f mm off target, focus %.1f x %.1f x %.1f mm" % (
        case["name"], colour_word, case["peak_kPa"] / 1e3, case["error_mm"],
        case["lateral_mm"][0], case["lateral_mm"][1], case["axial_mm"])


def build_static_scene():
    """Everything fus_scene.py shows, built from the files in slicer/data/."""
    scene = read_scene()
    off, on = scene["cases"]                          # MATLAB wrote them in this order: uncorrected, corrected
    ct, skull = show_head(os.path.join(DATA, scene["head_ct"]))
    show_transducer(scene["elements_local_mm"], scene["transducer_to_head"], on["delays_us"])
    add_point("Target", scene["target_mm"], GREEN, glyph="Cross2D", size_mm=6.0, label=True)

    volumes = []
    for case, color in ((off, YELLOW), (on, RED)):
        volume = slicer.util.loadVolume(os.path.join(DATA, case["file"]), {"show": False})
        volume.SetName("Pressure (kPa): " + case["name"])
        volume.CreateDefaultDisplayNodes()
        style_pressure(volume, on["peak_kPa"])        # same colour scale for both, so they can be compared by eye
        # half the peak pressure = -6 dB: the usual definition of the focal spot
        add_model(surface_from_volume(volume, 0.5 * case["peak_kPa"]), "-6 dB focus: " + case["name"],
                  color, opacity=0.6, outline_in_slices=True)
        add_point("Focus: " + case["name"], case["focus_mm"], color)
        volumes.append(volume)

    show_layers(ct, volumes[1])                       # corrected field on top of the phantom
    apex = np.array(scene["transducer_to_head"])[:3, 3]
    arrange_views(on["focus_mm"], apex)
    set_view_text("Focused ultrasound through the skull, %.0f kHz, %d elements\n%s\n%s" % (
        scene["f0_kHz"], len(scene["elements_local_mm"]), describe(off, "yellow"), describe(on, "red")))
    print("Scene ready. The slice views show the corrected field; to see the uncorrected one, "
          "pick the other 'Pressure (kPa)' volume as foreground (pin icon in a slice view).")


if __name__ == "__main__":        # true when Slicer runs this file directly; false when fus_live.py imports it
    build_static_scene()
