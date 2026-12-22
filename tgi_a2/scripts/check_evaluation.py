"""CPU-only synthetic boundaries, including asynchronous resets and terminal contact."""

import math
import torch
from tgi_a2.evaluation import EpisodeMetrics

metrics = EpisodeMetrics(4, "cpu", 0.02)
state = torch.zeros(4, 37)
state[:, 3] = 1.0
state[:, 0] = torch.tensor([0.4999, 0.5, 0.1, 0.1])
out = dict(s1=state, cmd=torch.zeros(4, 4), c1=torch.ones(4, 4), term=torch.tensor([False, False, True, False]))
for step in range(1, 401):
    out["c1"][:, 0] = step > 100
    out["c1"][:, 1] = step % 2
    out["c1"][:, 2] = 0
    if step == 399:
        out.update(ep_ids=torch.tensor([3]), ep_len=torch.tensor([399]))
        state[0, 3:5] = torch.tensor([math.cos(0.3), math.sin(0.3)])
    if step == 400:
        out.update(ep_ids=torch.tensor([0, 1, 2]), ep_len=torch.full((3,), 400))
        state[0, 3:6] = torch.tensor([math.cos(0.2), 0.0, math.sin(0.2)])
    result = metrics.update(out)
    if step == 399:
        assert result["strict_success"] == [False]
assert result["strict_success"] == [True, False, False]
for leg, contact, air in zip(("FL", "FR", "RL", "RR"), (0.75, 0.5, 0, 1), (2, 0.02, 8, 0)):
    assert result[leg + "_contact"][0] == contact
    assert abs(result[leg + "_air_max_s"][0] - air) < 1e-6
assert abs(result["roll_peak_deg"][0] - math.degrees(0.6)) < 1e-4
assert abs(result["pitch_peak_deg"][0] - math.degrees(0.4)) < 1e-4
assert metrics.contacts[3].tolist() == [1, 0, 0, 1] and not metrics.contacts[:3].any()
print("EVAL_BOUNDARIES_OK")
