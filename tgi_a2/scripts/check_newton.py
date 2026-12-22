"""Exercise Newton and TGI without creating a trainer or loading weights."""

import time
import torch
from tgi_a2.mdp.interface import ISAAC_JOINTS
from tgi_a2.mdp.rotations import quat_to_mat
from tgi_a2.env.sim import IsaacLocoSim
from tgi_a2.policy_io import build_mdp
from tgi_a2.constants import CONTACT_BODIES, FOOT_BODIES
from tgi_a2.mdp import normalize_xi
from tgi_a2.world_model.networks import ImpulseWorldModel

torch.manual_seed(0)
dev = "cuda:0"
sim = IsaacLocoSim(16, dev, seed=0)
robot = sim.robot
d = robot.data

mdp = build_mdp(sim, dev)
kin = mdp.kin
reference = torch.tensor([(100, 4, 120), (100, 4, 120), (150, 6, 180)] * 4, device=dev).float()
torch.testing.assert_close(torch.stack((mdp.kp, mdp.kd, mdp.limit), 1), reference)
torch.testing.assert_close(sim.default_q, torch.tensor([-0.1, 0.9, -1.8] * 2 + [0.1, 0.9, -1.8] * 2, device=dev))
torch.testing.assert_close(sim.action_scale, torch.full_like(sim.default_q, 0.5))

assert [sim.contact.sensor_names[i] for i in sim.cbodies] == list(CONTACT_BODIES)
assert [sim.contact.sensor_names[i] for i in sim.feet] == list(FOOT_BODIES)
groups = mdp.terrain.sphere_group
owners = [sim.kin_model.body(b).name for b, offsets in kin.col for _ in offsets]
assert (groups.sum(0) == 1).all()
assert [CONTACT_BODIES[i + 4] for i in groups.argmax(0).tolist()] == owners
print("groups", groups.sum(1), "wm terrain", mdp.terrain.wm_dim)
feet = [robot.body_names.index(n) for n in FOOT_BODIES]
peak = torch.zeros(13, device=dev)
err = torch.zeros((), device=dev)
assert sim.dt == 0.02 and sim.cfg.sim.dt == 0.005 and sim.decimation == 4
assert set(sim.lag.tolist()) == set(range(5))
samples, targets = [], []
update = sim.env.scene.update


def capture(dt):
    update(dt)
    samples.append(sim.contact.data.net_forces_w.torch[:, sim.cbodies].clone())
    targets.append(d.joint_pos_target.torch[:, sim.i_of_m].clone())


sim.env.scene.update = capture
for t in range(80):
    a = torch.sin(torch.arange(12, device=dev) + t * 0.25).expand(sim.N, -1)
    a = mdp.jmap.to_mj(a * (0.05 if t < 30 else 1.5))
    samples.clear()
    targets.clear()
    prev = sim.act_term.processed_actions[:, sim.i_of_m].clone()
    tr = sim.step(a)
    assert len(samples) == 4
    for k, target in enumerate(targets):
        expected = torch.where((k < sim.lag)[:, None], prev, mdp.joint_target(a))
        torch.testing.assert_close(target, expected)
    torch.testing.assert_close(tr["f1"], torch.stack(samples[::-1], 1).mean(1))
    torch.testing.assert_close(tr["c1"], (samples[-1][:, :4].norm(dim=-1) > 1).float())
    peak = torch.maximum(peak, tr["f1"].norm(dim=-1).amax(0))
    pose = d.body_link_pose_w.torch[:, feet]
    offset = quat_to_mat(pose[..., [6, 3, 4, 5]])[..., 2] * -0.275
    err = torch.maximum(err, (kin.forward(*sim.state())[0] - pose[..., :3] - offset).abs().max())
print("peak", peak, "foot error", err)
wm = ImpulseWorldModel(mdp.terrain.wm_dim, (1024,) * 3, kin.joint_mask(CONTACT_BODIES)).to(dev)
S = tuple(x.detach().requires_grad_() for x in sim.state())
tf, geo = mdp.wm_inputs(S)
state, logits, force, prob = wm.step_full(
    S, tf, mdp.joint_target(a), mdp.joint_target(sim.a_prev), normalize_xi(sim.xi()), geo
)
assert force.shape == (sim.N, 13, 3)
assert all(x.isfinite().all() for x in (*state, logits, force, prob, tf))
grad = torch.autograd.grad(force.sum() + tf.sum(), (S[0], S[4]))
print("grad", [g.abs().max().item() for g in grad])
assert all(g.isfinite().all() and g.abs().max() > 0 for g in grad)

assert err < 5e-5 and peak.isfinite().all() and (peak > 1).all()
print("actual action applications per step", sim.act_term._k, "expected", sim.decimation)
assert sim.act_term._k == 4
sim.env.scene.update = update
saturated = torch.zeros_like(mdp.limit, dtype=torch.bool)
order = [ISAAC_JOINTS.index(n) for n in sim.joint_names]
for scale in (0.1, 8.0, -8.0):
    policy = torch.linspace(0.5, 1.0, 12, device=dev).expand(sim.N, -1) * scale
    a = mdp.jmap.to_mj(policy)
    torch.testing.assert_close(a, policy[:, order])
    prev = sim.act_term.processed_actions[:, sim.i_of_m].clone()
    sim.act_term.process_actions(a[:, sim.m_of_i])
    for k in range(sim.decimation):
        sim.act_term.apply_actions()
        robot.write_data_to_sim()
        target = torch.where((k < sim.lag)[:, None], prev, mdp.joint_target(a))
        torch.testing.assert_close(d.joint_pos_target.torch[:, sim.i_of_m], target)
        q, qd = sim.state()[-2:]
        tau = mdp.kp * (target - q) - mdp.kd * qd
        saturated |= (tau.abs() >= mdp.limit).any(0)
        sim.env.sim.step(render=False)
        torch.testing.assert_close(d.computed_torque.torch[:, sim.i_of_m], tau, atol=1e-4, rtol=1e-5)
        torch.testing.assert_close(
            d.applied_torque.torch[:, sim.i_of_m], tau.clamp(-mdp.limit, mdp.limit), atol=1e-4, rtol=1e-5
        )
        sim.env.scene.update(dt=sim.cfg.sim.dt)
assert saturated.all()
print("PASS PD", mdp.kp, mdp.kd, mdp.limit)
# Diagnostic only. Time the same zero-action workload after warmup.
zero = torch.zeros_like(a)
for fused in (False, True):
    sim.env.sim.physics_manager.set_decimation(4 if fused else 1)
    sim.env._physics_handles_decimation = fused
    for _ in range(30):
        sim.step(zero)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(200):
        sim.step(zero)
    torch.cuda.synchronize()
    print("fused", fused, "applications", sim.act_term._k, "transitions/s", 200 * sim.N / (time.perf_counter() - start))
sim.env.close()
