# Classical spin liquid on the kagome lattice — Monte Carlo and pinch points

The kagome lattice (corner-sharing triangles) with antiferromagnetic Heisenberg interactions is one of the
textbook examples of **geometric frustration**: the spins cannot satisfy all bonds at once, and instead of
ordering they form a strongly correlated **classical spin liquid**.

$$H = J\sum_{\langle ij\rangle}\mathbf S_i\cdot\mathbf S_j,\qquad J=1>0,\quad |\mathbf S_i|=1$$

![Structure factor in the paramagnet, in the spin liquid and the T→0 theory](figures/structure_factor.png)

## What you see

* **T = 1 (paramagnet):** broad, featureless correlations.
* **T = 0.003 (spin liquid):** every triangle has zero total spin, $\mathbf S_1+\mathbf S_2+\mathbf S_3=0$
  ($E/N\to-1$), but there is still no long-range order. This local constraint acts like a
  divergence-free field and leaves sharp, bow-tie-shaped **pinch points** in the structure factor
  (the narrow dark necks).
* **T → 0 theory:** the same pattern predicted from the flat band of the interaction matrix $J_{ss'}(\mathbf q)$:
  only the flat band survives the triangle constraint.

At very low temperature thermal fluctuations favour coplanar states ("order by disorder"), which adds the
bright spots at the corners of the extended zone on top of the flat-band pattern.

## Quick start

```bash
pip install -r requirements.txt
python run_demo.py        # about 15 s; writes figures/structure_factor.png
```

## Use it from Python

```python
import numpy as np
from kagome import KagomeHeisenberg

m = KagomeHeisenberg(L=24, seed=0)            # 3 x 24 x 24 = 1728 spins
for T in np.geomspace(1.0, 0.003, 1500):      # slow cooling
    m.sweep(T)
print(m.energy() / m.N)                       # ≈ -1: every triangle has zero total spin
qx, qy, Sq = m.structure_factor()             # S(q) on a grid in extended zones
```

## How it works

* **Lattice.** Bravais vectors $\mathbf a_1=(1,0)$, $\mathbf a_2=(1/2,\sqrt3/2)$; three spins per cell, at
  $0$, $\mathbf a_1/2$ and $\mathbf a_2/2$. Spins of the same sublattice are never neighbours, so a whole
  sublattice is updated at once with NumPy.
* **Updates.** One heat-bath sweep (spins drawn exactly from $e^{\mathbf S\cdot\mathbf h/T}$) plus three
  **over-relaxation** sweeps (each spin reflected about its local field, at no energy cost), which
  decorrelate the system much faster at low temperature.
* **Structure factor.** $S(\mathbf q)=\frac1N\left|\sum_i \mathbf S_i e^{i\mathbf q\cdot\mathbf r_i}\right|^2$,
  computed with one FFT per sublattice and averaged over many configurations. It satisfies the sum rule
  $\langle S(\mathbf q)\rangle=1$, which the script checks.

## Ideas to explore

* Add a second-neighbour coupling $J_2$: small negative or positive values turn the pinch points into
  Bragg peaks of $\mathbf q=0$ or $\sqrt3\times\sqrt3$ order.
* Watch the pinch points sharpen as $T$ goes down: their width is set by the density of "defect" triangles.
* Replace Heisenberg by Ising spins and compare.

---
Part of a set of small, readable physics simulations by [H. Diego Rosales](https://diegorosales.ar)
(CONICET & UNLP), who works on frustrated magnetism and spin liquids. An interactive version runs in the
browser at [diegorosales.ar/simulations](https://diegorosales.ar/simulations.html).
