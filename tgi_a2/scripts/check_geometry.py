"""Compare the actual USD box union with both generations of base spheres."""

from pathlib import Path
import mujoco
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics

assets = Path(__file__).resolve().parents[1] / "src/tgi_a2/assets"
stage = Usd.Stage.Open(str(assets / "a2.usda"))
boxes = []
for prim in stage.GetPrimAtPath("/A2/base").GetChildren():
    if not prim.HasAPI(UsdPhysics.CollisionAPI):
        continue
    assert prim.IsA(UsdGeom.Cube)
    transform = np.array(UsdGeom.Xformable(prim).GetLocalTransformation())
    axes = transform[:3, :3]
    scale = np.linalg.norm(axes, axis=1)
    boxes.append((transform[3, :3], axes / scale[:, None], scale * UsdGeom.Cube(prim).GetSizeAttr().Get() / 2))
assert len(boxes) == 5
m = mujoco.MjModel.from_xml_path(str(assets / "a2.xml"))
for j in range(1, m.njnt):
    joint = UsdPhysics.RevoluteJoint.Get(stage, "/A2/" + m.joint(j).name)
    limits = [joint.GetLowerLimitAttr().Get(), joint.GetUpperLimitAttr().Get()]
    np.testing.assert_allclose(np.deg2rad(limits), m.jnt_range[j], atol=1e-6)
    np.testing.assert_allclose(np.eye(3)["XYZ".index(joint.GetAxisAttr().Get())], m.jnt_axis[j])
    np.testing.assert_allclose(joint.GetLocalPos0Attr().Get(), m.body_pos[m.jnt_bodyid[j]], atol=1e-6)
for leg in ("FL", "FR", "RL", "RR"):
    sphere = UsdGeom.Sphere.Get(stage, f"/A2/{leg}_FOOT/geom_0")
    assert sphere.GetPrim().HasAPI(UsdPhysics.CollisionAPI)
    assert sphere.GetRadiusAttr().Get() == 0.032
    np.testing.assert_allclose(
        sphere.GetPrim().GetAttribute("xformOp:translate").Get(), m.site(leg + "_FOOT_site").pos, atol=1e-7
    )
ids = [i for i in range(m.ngeom) if m.geom(i).name.startswith("base")]
assert all(m.geom_bodyid[i] == m.body("base").id and m.geom_type[i] == mujoco.mjtGeom.mjGEOM_SPHERE for i in ids)

# Equal-area sampling over all box faces. The five boxes are disjoint.
rng = np.random.default_rng(0)
faces = [(p, R, h, i, s) for p, R, h in boxes for i in range(3) for s in (-1, 1)]
weights = np.array([h.prod() / h[i] for _, _, h, i, _ in faces])
samples = []
for (p, R, h, i, s), count in zip(faces, rng.multinomial(50000, weights / weights.sum())):
    local = rng.uniform(-1, 1, (count, 3))
    local[:, i] = s
    samples.append((local * h) @ R + p)
surface = np.concatenate(samples)
# Support values give the first contact with an approaching plane.
dirs = rng.normal(size=(20000, 3))
dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
dirs = np.vstack([dirs, np.eye(3), -np.eye(3)])
truth = np.maximum.reduce([dirs @ p + np.abs(dirs @ R.T) @ h for p, R, h in boxes])


def measure(centers, radii):
    gap = (np.linalg.norm(surface[:, None] - centers, axis=-1) - radii).min(1)
    plane = (dirs @ centers.T + radii).max(1) - truth
    print(len(centers), "spheres; mm; plane +xyz -xyz", np.round(1000 * plane[-6:], 2))
    metrics = []
    for name, x in (("surface", gap), ("plane", plane[:-6])):
        values = np.array([abs(x).mean(), np.percentile(abs(x), 95), x.min(), x.max()])
        print(name, "MAE P95 min max", np.round(values * 1000, 2))
        metrics.extend(values[:2])
    return np.array(metrics)


old = measure(np.array([(x, 0, 0.007) for x in np.linspace(-0.30, 0.30, 5)]), np.full(5, 0.085))
new = measure(m.geom_pos[ids], m.geom_size[ids, 0])
assert (new < old).all()
