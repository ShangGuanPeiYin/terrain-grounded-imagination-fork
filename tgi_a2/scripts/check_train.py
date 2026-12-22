"""Isolated component exercise. No checkpoint input or output."""

from pathlib import Path
import os
import torch
from tgi_a2.training.config import parse_args
from tgi_a2.training.trainer import Trainer
from tgi_a2.mdp import normalize_xi, unflatten_state


def gradients(model):
    norms = torch.stack([p.grad.norm() for p in model.parameters() if p.grad is not None])
    assert norms.isfinite().all() and norms.max() > 0
    return norms.norm().item()


def memory(stage):
    torch.cuda.synchronize()
    print(
        stage,
        "GB allocated/reserved peak, free/total",
        [
            round(v / 1e9, 3)
            for v in (torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved(), *torch.cuda.mem_get_info())
        ],
    )


@torch.no_grad()
def rewards(mdp, data, dt):
    S = unflatten_state(data["s1"][0])
    prev = unflatten_state(data["s"][0])
    K = mdp.context(S)
    K["ff"] = data["f1"][0, :, :4].norm(dim=-1)
    cmd = data["cmd"][0].clone()
    args = (S, K, data["c1"][0], data["a"][0], data["a_prev"][0], cmd, dt)
    r, terms = mdp.reward(
        *args, terms=True, prev=(*prev[2:4], prev[5], mdp.context(prev)["fv"]), d=mdp.soft_termination(S, K)
    )
    assert all(x.isfinite().all() for x in (r, *terms.values()))
    print("reward mean", r.mean().item(), {k: v.mean().item() for k, v in terms.items()})
    # Reconstruct the signed reward independently using the reference weights.
    weights = dict(
        pos=100,
        head=50,
        move=5,
        stand=5,
        term=-500,
        events=-1,
        roll=-0.1,
        joint=-0.001,
        rate=-0.01,
        link_acc=-0.001,
        qlim=-1000,
        qdlim=-1,
        taulim=-1,
        power=-0.002,
        self=-2,
        face=2,
        lat=-1,
        impact=-3,
    )
    assert terms.keys() == weights.keys()
    torch.testing.assert_close(r, sum(weights[k] * v for k, v in terms.items()) * dt, atol=1e-4, rtol=1e-5)
    cmd[:, :2] = S[0][:, :2]
    cmd[:, 2] = torch.atan2(S[1][:, 1, 0], S[1][:, 0, 0])
    cmd[:, 3] = 1.0
    K["ff"] = torch.zeros_like(K["ff"])
    near = mdp.reward(*args)
    torch.testing.assert_close(
        mdp.reward(*args, d=torch.ones_like(near)) - near, torch.full_like(near, -500 * dt), atol=1e-4, rtol=1e-5
    )
    K["ff"][:, 0] = 700.0
    assert (mdp.reward(*args) < near).all()
    K["ff"].zero_()
    cmd[:, 0] += 3.0
    assert (mdp.reward(*args) < near).all()


def check_critic_reuse(trainer, data):
    """Compare the original flat recomputation with per-step cached geometry."""
    mdp = trainer.mdp
    h, b = 4, 32
    raw = data["s1"][: h + 1, :b].detach().requires_grad_()
    c = data["c1"][: h + 1, :b].detach().requires_grad_()
    cmd = data["cmd"][: h + 1, :b]
    xi = normalize_xi(data["xi"][: h + 1, :b])

    def flat(x):
        return x.flatten(0, 1)

    def original(start):
        S = unflatten_state(flat(raw[start:]))
        return mdp.critic_features(S, mdp.context(S), flat(c[start:]), flat(cmd[start:]), flat(xi[start:]))

    expected = original(1)
    states = [unflatten_state(x) for x in raw.unbind()]
    cached = [mdp.context(S) for S in states]
    S = tuple(torch.cat(xs) for xs in zip(*states[1:]))
    K = {k: torch.cat([ctx[k] for ctx in cached[1:]]) for k in ("tf", "fp")}
    actual = mdp.critic_features(S, K, flat(c[1:]), flat(cmd[1:]), flat(xi[1:]))
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
    with torch.no_grad():
        x0 = mdp.critic_features(states[0], cached[0], c[0], cmd[0], xi[0])
        full = torch.cat((x0.unsqueeze(0), actual.detach().view(h, b, -1)))
        torch.testing.assert_close(flat(full), original(0), rtol=1e-5, atol=1e-5)
    grads = [torch.autograd.grad(trainer.critic(x).sum(), (raw, c)) for x in (actual, expected)]
    for a, e in zip(*grads):
        torch.testing.assert_close(a, e, rtol=1e-4, atol=1e-5)
    print(
        "critic max feature/gradient errors",
        (actual - expected).abs().max().item(),
        [(a - e).abs().max().item() for a, e in zip(*grads)],
    )


cfg = parse_args()
print("allocator", os.getenv("PYTORCH_ALLOC_CONF", "default"))
assert cfg.resume is None and cfg.num_envs == 1024 and cfg.buffer_steps == 200
Path(cfg.log_dir).mkdir(parents=True, exist_ok=False)
trainer = Trainer(cfg)
collector, buffer = trainer.collector, trainer.buffer
collector.collect(cfg.warmup_steps, False)
collector.collect(cfg.buffer_steps - cfg.warmup_steps, False)
assert buffer.size == 200 and collector.steps == 204800
assert all(x.isfinite().all() for x in buffer.data.values())
print("replay", buffer.size, collector.steps, "peak N", buffer.data["f1"].norm(dim=-1).amax((0, 1)))
memory("replay")
rewards(trainer.mdp, buffer.data, trainer.sim.dt)
check_critic_reuse(trainer, buffer.data)
for i in range(cfg.wm_batches):
    stats = trainer.wm_update()
    assert all(x.isfinite().all() for x in stats)
    assert trainer.last_force.isfinite().all()
    print("WM", i, stats, gradients(trainer.wm))
memory("WM")
fpm = trainer.fpm_trainer
fpm.refresh_labels(buffer, trainer.mdp.kin)
assert fpm.n_cand > 0 and fpm.labels[fpm.valid].isfinite().all()
loss = fpm.update(buffer, trainer.mdp, cfg.fpm_batch, steps=cfg.fpm_steps)
assert loss.isfinite()
print("FPM", fpm.n_cand, loss, gradients(trainer.fpm))
memory("FPM")
for active in (False, True):
    for overlap in (False, False, True):
        job = collector.start(2, active, overlap=overlap)
        assert ("thread" in job) == overlap
        try:
            stats = trainer.policy_update(active)
            assert all(x.isfinite().all() for x in stats)
            print("policy", active, overlap, stats, gradients(trainer.pi), gradients(trainer.critic))
        finally:
            collector.finish(job)
        memory("policy")
assert collector.steps == 212 * 1024
# Consecutive overlapping collections with the default UTD cadence and full
# update workload. Defer scalar reads until the simulator thread has joined.
for index, steps in enumerate((2, 3, 2, 3, 2, 3)):
    job = collector.start(steps, True, overlap=True)
    try:
        wm = [trainer.wm_update() for _ in range(cfg.wm_batches)]
        if index == 0:
            fpm.refresh_labels(buffer, trainer.mdp.kin)
        loss = fpm.update(buffer, trainer.mdp, cfg.fpm_batch, steps=cfg.fpm_steps)
        stats = trainer.policy_update(True)
    finally:
        collector.finish(job)
    assert fpm.n_cand > 0 and loss.isfinite()
    assert all(x.isfinite().all() for batch in wm for x in batch)
    assert all(x.isfinite().all() for x in stats)
    print("overlap", index, steps, fpm.n_cand, loss, stats, gradients(trainer.pi), gradients(trainer.critic))
    memory("overlap")
assert collector.steps == 227 * 1024
assert all(x.isfinite().all() for x in buffer.data.values())
trainer.sim.env.close()
print("INTEGRATION_OK")
