"""Constants shared by the training simulator, imagination and evaluation."""

import os

NUM_J = 12
NUM_FEET = 4
STATE_DIM = 3 + 4 + 3 + 3 + NUM_J + NUM_J  # p, quat(wxyz), v_w, w_w, q, qd
# foot friction, base com offset(3), encoder bias(12), joint friction loss, joint damping, armature scale,
# actuation lag (physics steps), base added mass
XI_DIM = 1 + 3 + NUM_J + 5
MAX_LAG = 4  # physics steps of 5 ms -> up to 20 ms actuation latency

ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
KIN_MJCF = os.path.join(ASSETS, "a2.xml")
LEGS = ("FL", "FR", "RL", "RR")
FOOT_BODIES = tuple(f"{leg}_FOOT" for leg in LEGS)
FOOT_SITES = tuple(f"{name}_site" for name in FOOT_BODIES)
FOOT_RADIUS = 0.032
BASE_BODY = "base"
CONTACT_BODIES = FOOT_BODIES + tuple(f"{leg}_{part}" for part in ("calf", "THIGH") for leg in LEGS) + (BASE_BODY,)
NUM_CB = len(CONTACT_BODIES)
# Unitree unitree_rl_mjlab A2 gains and torque limits, in N m.
DRIVES = {"hip": (100., 4., 120.), "thigh": (100., 4., 120.), "calf": (150., 6., 180.)}
POSE = {".*L_hip_joint": -0.1, ".*R_hip_joint": 0.1, ".*thigh_joint": 0.9, ".*calf_joint": -1.8}
