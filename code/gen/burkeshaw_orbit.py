"""One real orbit of the Burke-Shaw system at the setting of the part 2 example question (probe id p001-db-anon-chaotic).
Equations and textbook parameters as in dysts (flows.py, class BurkeShaw; chaotic_attractors.json: e = 13, n = 10):
    x' = -n x - n y,   y' = y - n x z,   z' = n x y + e
The question sets e to 1.036 times its textbook value (probe/items/probe.jsonl: value 13.464285714285715).
Integrator: RK4, dt = 0.0005, from the dysts initial condition; the first 50 time units are dropped as transient.
Writes data/orbit_burkeshaw.npz (x, y, z every 0.004 time units for 30 time units).
"""
import numpy as np
from pathlib import Path

E, N, DT = 13.464285714285715, 10.0, 0.0005
IC = np.array([-0.79153188, 0.65244479, 0.22517831])


def rhs(s):
    x, y, z = s
    return np.array([-N * x - N * y, y - N * x * z, N * x * y + E])


def rk4(s):
    k1 = rhs(s)
    k2 = rhs(s + DT / 2 * k1)
    k3 = rhs(s + DT / 2 * k2)
    k4 = rhs(s + DT * k3)
    return s + DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


s, keep = IC.copy(), []
for k in range(int(80 / DT)):
    s = rk4(s)
    if k * DT >= 50 and k % 8 == 0:
        keep.append(s.copy())
out = Path(__file__).resolve().parents[2] / "data/orbit_burkeshaw.npz"
np.savez_compressed(out, xyz=np.array(keep, dtype=np.float32), e=E, n=N, dt=DT * 8)
print(out, len(keep), np.array(keep).min(0).round(2), np.array(keep).max(0).round(2))
