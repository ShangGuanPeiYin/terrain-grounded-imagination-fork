"""Post-physics metrics. Always consume the pre-reset transition snapshot."""

import torch

from .constants import LEGS
from .mdp.rotations import quat_to_mat


class EpisodeMetrics:
    def __init__(self, n, device, dt):
        self.dt = dt
        self.contacts = torch.zeros(n, 4, device=device, dtype=torch.long)
        self.air = torch.zeros_like(self.contacts)
        self.longest = torch.zeros_like(self.contacts)
        self.angles = torch.zeros(n, 2, device=device)

    def update(self, out):
        contact = out["c1"].bool()
        self.contacts += contact
        self.air = (self.air + 1).masked_fill(contact, 0)
        self.longest = torch.maximum(self.longest, self.air)
        R = quat_to_mat(out["s1"][:, 3:7])
        roll = torch.atan2(R[:, 2, 1], R[:, 2, 2])
        pitch = torch.asin((-R[:, 2, 0]).clamp(-1, 1))
        self.angles = torch.maximum(self.angles, torch.stack((roll, pitch), 1).abs().rad2deg())
        if "ep_ids" not in out:
            return {}
        ids, length = out["ep_ids"], out["ep_len"]
        p = out["s1"][ids, :3]
        goal = out["cmd"][ids, :2]
        dist = (p[:, :2] - goal).norm(dim=1)
        strict = (length == round(8 / self.dt)) & ~out["term"][ids] & (dist < 0.5)
        values = dict(
            end_x=p[:, 0],
            end_y=p[:, 1],
            end_z=p[:, 2],
            goal_x=goal[:, 0],
            goal_y=goal[:, 1],
            distance_m=dist,
            strict_success=strict,
            terminated=out["term"][ids],
            roll_peak_deg=self.angles[ids, 0],
            pitch_peak_deg=self.angles[ids, 1],
        )
        for j, leg in enumerate(LEGS):
            values[leg + "_contact"] = self.contacts[ids, j] / length
            values[leg + "_air_max_s"] = self.longest[ids, j] * self.dt
        for x in (self.contacts, self.air, self.longest, self.angles):
            x[ids] = 0
        return {k: v.tolist() for k, v in values.items()}
