# What the trained 3D networks predict, next to the k-Wave "truth", in 3D Slicer.
# Run:  open_nn3d.cmd   (after  ai\.venv\Scripts\python.exe ai\demo3d_export.py)
#   or  Slicer.exe --python-script nn3d_demo.py
#
# Top row: four slice views through the focus, CT in grey with the pressure on top
#   k-Wave (truth) | network + our physics | network, CT only | our linear model alone
# Bottom: 3D view. Skull surface, k-Wave focus (white mesh) and the network's focus
#   (red) drawn as the -6 dB surface, i.e. where pressure is at least half its peak.
# All slice views move together: scroll in any of them, or use the slider in each view's bar.
import json
import os

import qt
import slicer
import vtk

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "nn3d")
info = json.load(open(os.path.join(DATA, "info.json")))

PANELS = [  # (file, title shown in the view, slice view name)
    ("kwave", "k-Wave simulation (truth)", "Panel1"),
    ("nn_physics", "Network + our physics", "Panel2"),
    ("nn_ct_only", "Network, CT only", "Panel3"),
    ("linear", "Our linear model alone", "Panel4"),
]

# ---- layout: four slice views in a row, one 3D view below (Slicer layouts are written in XML)
row = "".join(
    '<item><view class="vtkMRMLSliceNode" singletontag="%s">'
    '<property name="orientation" action="default">Axial</property>'
    '<property name="viewlabel" action="default">%d</property>'
    '<property name="viewcolor" action="default">#808080</property></view></item>' % (name, i + 1)
    for i, (_, _, name) in enumerate(PANELS))
LAYOUT = ('<layout type="vertical" split="true"><item splitSize="550"><layout type="horizontal">%s</layout></item>'
          '<item splitSize="450"><view class="vtkMRMLViewNode" singletontag="1"/></item></layout>' % row)
LAYOUT_ID = 5801
lm = slicer.app.layoutManager()
lm.layoutLogic().GetLayoutNode().AddLayoutDescription(LAYOUT_ID, LAYOUT)
lm.setLayout(LAYOUT_ID)

try:
    slicer.modules.DataProbeInstance.infoWidget.sliceAnnotations.sliceViewAnnotationsEnabled = False
except AttributeError:
    pass   # older Slicer: its own corner text stays, ours may be hidden

# ---- volumes
ct = slicer.util.loadVolume(os.path.join(DATA, "ct.nrrd"), {"name": "CT", "show": False})
ct.GetDisplayNode().SetAutoWindowLevel(False)
ct.GetDisplayNode().SetWindowLevel(2000, 600)          # bone bright, soft tissue dark grey
fields = {}
for key, title, _ in PANELS:
    v = slicer.util.loadVolume(os.path.join(DATA, key + ".nrrd"), {"name": title, "show": False})
    dn = v.GetDisplayNode()
    colors = slicer.mrmlScene.GetFirstNodeByName("Inferno") or slicer.mrmlScene.GetFirstNodeByName("ColdToHotRainbow")
    dn.SetAndObserveColorNodeID(colors.GetID())        # dark = weak, bright yellow = strong
    dn.SetAutoWindowLevel(False)
    dn.SetWindowLevelMinMax(0.0, 1.0)                  # same colour scale for every panel: 0 to its own peak
    dn.SetApplyThreshold(True)
    dn.SetLowerThreshold(0.1)                           # below 10 % of peak: transparent, so the CT shows through
    dn.SetUpperThreshold(10.0)
    fields[key] = v

# ---- each slice view: CT behind, its own pressure field in front, title in the corner
focus_ras = [0.0, 0.0, 0.0]
ijk_to_ras = vtk.vtkMatrix4x4()
ct.GetIJKToRASMatrix(ijk_to_ras)
p = ijk_to_ras.MultiplyPoint(list(info["focus_ijk"]) + [1])
focus_ras = p[:3]
for key, title, name in PANELS:
    widget = lm.sliceWidget(name)
    logic = widget.sliceLogic()
    comp = logic.GetSliceCompositeNode()
    comp.SetBackgroundVolumeID(ct.GetID())
    comp.SetForegroundVolumeID(fields[key].GetID())
    comp.SetForegroundOpacity(0.85)
    comp.SetLinkedControl(True)                         # moving one view moves all four
    widget.sliceController().setSliceVisible(False)
    logic.FitSliceToAll()
    widget.sliceView().cornerAnnotation().SetText(2, title)          # 2 = top-left corner
    s = info["scores"].get("linear" if key == "linear" else key)
    if s:
        widget.sliceView().cornerAnnotation().SetText(
            3, "error vs k-Wave %.2f\nfocus off by %.1f mm" % (s["relative_l2"], s["focal_position_error_mm"]))
    widget.sliceView().forceRender()



def go_to_focus():
    # Done after the views exist, and after every FitSliceToAll, which would reset the position.
    for _, _, name in PANELS:
        lm.sliceWidget(name).mrmlSliceNode().JumpSliceByCentering(*focus_ras)   # slice through the k-Wave focus


go_to_focus()
qt.QTimer.singleShot(500, go_to_focus)

# ---- 3D view: skull surface, k-Wave focus and the network's focus as -6 dB surfaces
def surface(volume, level, name, color, opacity, wire=False):
    mc = vtk.vtkFlyingEdges3D()
    mc.SetInputData(volume.GetImageData())
    mc.SetValue(0, level)
    xf = vtk.vtkTransform()                             # image voxels -> Slicer's RAS millimetres
    m = vtk.vtkMatrix4x4()
    volume.GetIJKToRASMatrix(m)
    xf.SetMatrix(m)
    tf = vtk.vtkTransformPolyDataFilter()
    tf.SetInputConnection(mc.GetOutputPort())
    tf.SetTransform(xf)
    tf.Update()
    node = slicer.modules.models.logic().AddModel(tf.GetOutput())
    node.SetName(name)
    d = node.GetDisplayNode()
    d.SetScalarVisibility(False)                        # one plain colour, not coloured by pressure
    d.SetColor(*color)
    d.SetOpacity(opacity)
    d.SetVisibility2D(False)
    if wire:
        d.SetRepresentation(1)                          # 1 = wireframe, so the red surface inside stays visible
    return node


surface(ct, 700, "Skull (CT > 700 HU)", (0.9, 0.85, 0.75), 0.25)
surface(fields["kwave"], 0.5, "k-Wave focus (-6 dB)", (1, 1, 1), 0.6, wire=True)
surface(fields["nn_physics"], 0.5, "Network + physics focus (-6 dB)", (0.9, 0.15, 0.1), 0.9)
view = lm.threeDWidget(0).threeDView()
view.resetCamera()
cam = lm.threeDWidget(0).threeDView().cameraNode()      # look at the focus from 120 mm away
cam.SetFocalPoint(*focus_ras)
cam.SetPosition(focus_ras[0] + 70, focus_ras[1] - 80, focus_ras[2] + 60)
cam.SetViewUp(0, 0, 1)
cam.ResetClippingRange()
lm.threeDWidget(0).mrmlViewNode().SetBoxVisible(False)
lm.threeDWidget(0).mrmlViewNode().SetAxisLabelsVisible(False)
print("Showing test head %s. Scroll in any slice view to move through the head." % info["sample"])
