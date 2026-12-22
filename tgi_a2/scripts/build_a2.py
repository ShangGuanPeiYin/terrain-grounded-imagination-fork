"""Generate Newton USD and differentiable MJCF from Unitree's collision and inertia data."""

from pathlib import Path
from xml.etree import ElementTree as ET
import math
from pxr import Gf, Usd, UsdGeom, UsdPhysics as P

assets = Path(__file__).resolve().parents[1] / "src/tgi_a2/assets"
root = ET.parse(assets / "unitree_a2.xml").getroot()
for tag in ("asset", "sensor"):
    root.remove(root.find(tag))
base = root.find("worldbody/body")
base.set("name", "base")
base.set("pos", "0 0 0.4")
for b in list(root.iter("body")):
    name = b.get("name")
    for g in b.findall("geom"):
        if g.get("mesh"):
            b.remove(g)
    if name.endswith("_thigh"):
        b.set("name", name.replace("thigh", "THIGH"))
    if name.endswith("_calf"):
        # Fixed child for independent contact sensing. Partition the same spatial
        # inertia at the same COM, so welded mass, COM and inertia are unchanged.
        foot = ET.SubElement(b, "body", name=name[:2] + "_FOOT", pos="0 0 0")
        i = b.find("inertial")
        fi = ET.SubElement(foot, "inertial", dict(i.attrib))
        for key in ("mass", "diaginertia"):
            vals = list(map(float, i.get(key).split()))
            for node, f in ((i, 0.9), (fi, 0.1)):
                node.set(key, " ".join(str(v * f) for v in vals))
        g = b.find("geom[@class='foot']")
        b.remove(g)
        foot.append(g)
        ET.SubElement(foot, "site", name=foot.get("name") + "_site", pos=g.get("pos"))

stage = Usd.Stage.CreateInMemory()
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)
P.SetStageKilogramsPerUnit(stage, 1.0)
robot = UsdGeom.Xform.Define(stage, "/A2").GetPrim()
stage.SetDefaultPrim(robot)
P.ArticulationRootAPI.Apply(robot)


def vec(node, key):
    return Gf.Vec3d(*map(float, node.get(key, "0 0 0").split()))


def quat(node):
    return Gf.Quatf(*map(float, node.get("quat", "1 0 0 0").split()))


def emit(b, parent=None, origin=Gf.Vec3d(0)):
    name = b.get("name")
    path = "/A2/" + name
    x = UsdGeom.Xform.Define(stage, path)
    off = vec(b, "pos") if parent else Gf.Vec3d(0)
    pos = origin + off
    x.AddTranslateOp().Set(pos)
    P.RigidBodyAPI.Apply(x.GetPrim())
    m = P.MassAPI.Apply(x.GetPrim())
    i = b.find("inertial")
    m.CreateMassAttr(float(i.get("mass")))
    m.CreateCenterOfMassAttr(Gf.Vec3f(vec(i, "pos")))
    m.CreateDiagonalInertiaAttr(Gf.Vec3f(vec(i, "diaginertia")))
    m.CreatePrincipalAxesAttr(quat(i))
    if parent:
        j = b.find("joint")
        if j is None:
            joint = P.FixedJoint.Define(stage, "/A2/" + name + "_fixed")
        else:
            joint = P.RevoluteJoint.Define(stage, "/A2/" + j.get("name"))
            joint.CreateAxisAttr("X" if j.get("axis") == "1 0 0" else "Y")
            lo, hi = map(float, j.get("range").split())
            joint.CreateLowerLimitAttr(math.degrees(lo))
            joint.CreateUpperLimitAttr(math.degrees(hi))
        joint.CreateBody0Rel().SetTargets([parent])
        joint.CreateBody1Rel().SetTargets([path])
        joint.CreateLocalPos0Attr(Gf.Vec3f(off))
        joint.CreateLocalPos1Attr(Gf.Vec3f(0))
        joint.CreateCollisionEnabledAttr(False)
    for k, g in enumerate(b.findall("geom")):
        p = path + "/geom_" + str(k)
        size = list(map(float, g.get("size").split()))
        if g.get("type") == "box":
            shape = UsdGeom.Cube.Define(stage, p)
            shape.CreateSizeAttr(2.0)
        elif g.get("type") == "cylinder":
            shape = UsdGeom.Cylinder.Define(stage, p)
            shape.CreateRadiusAttr(size[0])
            shape.CreateHeightAttr(2 * size[1])
            shape.CreateAxisAttr("Z")
        else:
            assert g.get("class") == "foot"
            shape = UsdGeom.Sphere.Define(stage, p)
            shape.CreateRadiusAttr(size[0])
        shape.AddTranslateOp().Set(vec(g, "pos"))
        shape.AddOrientOp().Set(quat(g))
        if len(size) == 3:
            shape.AddScaleOp().Set(Gf.Vec3f(*size))
        P.CollisionAPI.Apply(shape.GetPrim())
    for child in b.findall("body"):
        emit(child, path, pos)


emit(base)
(assets / "a2.usda").write_text(stage.GetRootLayer().ExportToString().rstrip() + "\n")


# Compact sphere/capsule approximation for differentiable clearance only.
def proxy(b, name, r, a, z=None):
    attrs = dict(
        name=name + "_collision", type="sphere" if z is None else "capsule", size=str(r), contype="0", conaffinity="0"
    )
    attrs["pos" if z is None else "fromto"] = " ".join(map(str, a if z is None else (*a, *z)))
    ET.SubElement(b, "geom", attrs)


# Main box: retain the exact top/bottom and reach the lateral faces.
# Thin boxes: sample along their long local axis, including their tilt.
layouts = [
    (0.085, [(x, y) for x in (-0.045, 0, 0.045) for y in (-0.067, 0, 0.067)]),
    (0.022, [(-0.020, 0), (0.020, 0)]),
    (0.018, [(0, 0)]),
    (0.023, [(0, y) for y in (-0.032, 0, 0.032)]),
    (0.021, [(0, y) for y in (-0.032, 0, 0.032)]),
]
for i, (box, (radius, points)) in enumerate(zip(base.findall("geom"), layouts, strict=True)):
    assert box.get("type") == "box"
    for j, (x, y) in enumerate(points):
        offset = quat(box).GetNormalized().Transform(Gf.Vec3f(x, y, 0))
        proxy(base, f"base{i}_{j}", radius, vec(box, "pos") + Gf.Vec3d(offset))
for leg, role in zip(("FL", "FR", "RL", "RR"), ("LF", "RF", "LH", "RH")):
    thigh = base.find(f".//body[@name='{leg}_THIGH']")
    calf = thigh.find("body")
    proxy(thigh, role + "_thigh", 0.034, (-0.02, 0, -0.03), (-0.02, 0, -0.22))
    proxy(thigh, role + "_knee", 0.04, (0, 0, -0.265))
    proxy(calf, role + "_shank", 0.018, (0.01, 0, -0.035), (0.025, 0, -0.24))
ET.indent(root)
ET.ElementTree(root).write(assets / "a2.xml", encoding="unicode")
