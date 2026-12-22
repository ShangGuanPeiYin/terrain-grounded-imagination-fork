"""Cross-check differentiable kinematics against MuJoCo and Unitree geometry."""

import re
import mujoco as mj
import numpy as np
import torch
from tgi_a2.constants import KIN_MJCF, FOOT_SITES, BASE_BODY, POSE, CONTACT_BODIES
from tgi_a2.mdp.kinematics import Kinematics
from tgi_a2.mdp.interface import JointMap, mirror_joints, BOOTSTRAP_FOOTHOLDS

m = mj.MjModel.from_xml_path(KIN_MJCF)
d = mj.MjData(m)
names = [m.joint(i).name for i in range(1, m.njnt)]
kin = Kinematics(m, names, "cpu", FOOT_SITES, [BASE_BODY])
assert kin.joint_mask(CONTACT_BODIES).sum(1).tolist() == [3] * 8 + [2] * 4 + [0]
jm = JointMap(names, "cpu")
x = torch.arange(12).float()
assert torch.equal(jm.to_mj(mirror_joints(mirror_joints(jm.to_isaac(x)))), x)
q0 = np.array([next(v for k, v in POSE.items() if re.fullmatch(k, n)) for n in names])
rng = np.random.default_rng(0)
for t in range(32):
    d.qpos[7:] = q0 if not t else rng.uniform(*m.jnt_range[1:].T)
    mj.mj_forward(m, d)
    q = torch.tensor(d.qpos[7:], dtype=torch.float32, requires_grad=True)
    z = torch.zeros(3)
    pts = kin.forward(torch.tensor(d.qpos[:3]).float(), torch.eye(3), z, z, q, torch.zeros_like(q))[0]
    np.testing.assert_allclose(pts.detach(), [d.site(n).xpos for n in FOOT_SITES], atol=1e-6)
    if not t:
        print("default feet", pts)
        np.testing.assert_allclose(pts.detach()[:, :2], BOOTSTRAP_FOOTHOLDS, atol=1e-4)
    pts.sum().backward()
    assert torch.isfinite(q.grad).all()
print("PASS", m.body_mass.sum(), kin.n_col)

# Compare the supplied unmodified Unitree model (without visual meshes) and
# the version with welded feet using full generalized inertia and gravity.
from xml.etree import ElementTree as ET
from pathlib import Path

src = ET.parse(Path(KIN_MJCF).with_name("unitree_a2.xml")).getroot()
src.remove(src.find("asset"))
for body in src.iter("body"):
    for geom in body.findall("geom"):
        if geom.get("mesh"):
            body.remove(geom)
ref = mj.MjModel.from_xml_string(ET.tostring(src, encoding="unicode"))
rd = mj.MjData(ref)
for _ in range(10):
    rd.qpos[:] = d.qpos
    rd.qpos[7:] = d.qpos[7:] = rng.uniform(*m.jnt_range[1:].T)
    inertia = []
    for model, data in ((m, d), (ref, rd)):
        mj.mj_forward(model, data)
        a = np.empty((model.nv, model.nv))
        mj.mj_fullM(model, data, a)
        inertia.append(a)
    np.testing.assert_allclose(*inertia, atol=1e-8)
    np.testing.assert_allclose(rd.qfrc_bias, d.qfrc_bias, atol=1e-8)
print("PASS Unitree generalized inertia and gravity")
