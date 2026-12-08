"""Kagome Heisenberg antiferromagnet: equal-time structure factor S(q) in the paramagnet and in the
classical spin liquid, compared with the T -> 0 flat-band prediction. Writes figures/structure_factor.png.

    python run_demo.py          # about 1 minute on a laptop
"""
import numpy as np
import matplotlib.pyplot as plt
from kagome import KagomeHeisenberg

L, SEED, N_MEAS = 24, 1, 1500


def measure(T):
    m = KagomeHeisenberg(L=L, seed=SEED)
    for t in np.geomspace(1.0, T, 1500) if T < 1 else [T] * 300:
        m.sweep(t)
    acc = 0
    for _ in range(N_MEAS):
        for _ in range(2):
            m.sweep(T)
        qx, qy, sq = m.structure_factor(n_zones=3)
        acc = acc + sq
    print(f"T = {T}:  E/N = {m.energy() / m.N:.4f}  (ground state: -1),  <S(q)> = {(acc / N_MEAS).mean():.3f}")
    return qx, qy, acc / N_MEAS


def hexagon(ax, R, **kw):
    a = np.linspace(0, 2 * np.pi, 7) + np.pi / 6     # hexagon vertices of a Brillouin zone
    ax.plot(R * np.cos(a), R * np.sin(a), **kw)


qx, qy, s_para = measure(1.0)
_, _, s_sl = measure(0.003)
s_th = KagomeHeisenberg.flat_band_theory(qx, qy)

fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
R1 = 4 * np.pi / 3                                   # first Brillouin zone (corner distance)
for ax, data, title in zip(axes, [s_para, s_sl, s_th],
                           ["T = 1: paramagnet", "T = 0.003: classical spin liquid", "T → 0 theory (flat band)"]):
    pc = ax.pcolormesh(qx, qy, data, cmap="magma", shading="auto", vmin=0, vmax=np.percentile(data, 97))
    hexagon(ax, R1, color="w", lw=0.8, alpha=0.7)
    for k in range(6):                               # neighbouring zones: pinch points sit at their centres
        c = 4 * np.pi / np.sqrt(3) * np.array([np.cos(np.pi / 2 + k * np.pi / 3), np.sin(np.pi / 2 + k * np.pi / 3)])
        a = np.linspace(0, 2 * np.pi, 7) + np.pi / 6
        ax.plot(c[0] + R1 * np.cos(a), c[1] + R1 * np.sin(a), color="w", lw=0.6, alpha=0.35)
    ax.set_xlim(-10, 10)
    ax.set_ylim(-10, 10)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=11)
    ax.set_xlabel(r"$q_x$")
    fig.colorbar(pc, ax=ax, shrink=0.8)
axes[0].set_ylabel(r"$q_y$")
fig.suptitle(f"Kagome Heisenberg antiferromagnet, L = {L} (3·L² = {3 * L * L} spins): structure factor S(q)")
fig.tight_layout()
fig.savefig("figures/structure_factor.png", dpi=150)
print("figure written to figures/structure_factor.png")
