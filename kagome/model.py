"""Classical Heisenberg antiferromagnet on the kagome lattice:

    H = J sum_<ij> S_i . S_j ,   J = 1 > 0 (antiferromagnetic), unit vectors S_i, k_B = 1.

Lattice: Bravais vectors a1 = (1, 0), a2 = (1/2, sqrt(3)/2); three sites per cell at
r_A = 0, r_B = a1/2, r_C = a2/2 (nearest-neighbour distance 1/2). Spins are stored as
S[s, i, j, :] (sublattice s, cell (i, j)). Sites of one sublattice are never neighbours, so a whole
sublattice is updated at once (heat bath + over-relaxation), vectorized with NumPy.
"""
import numpy as np

A1 = np.array([1.0, 0.0])
A2 = np.array([0.5, np.sqrt(3) / 2])
R_SUB = np.array([[0.0, 0.0], A1 / 2, A2 / 2])


def _sh(x, di, dj):
    """Value at cell (i+di, j+dj), periodic."""
    return np.roll(np.roll(x, -di, axis=0), -dj, axis=1)


class KagomeHeisenberg:
    def __init__(self, L=24, J=1.0, seed=None):
        self.L, self.J = L, J
        self.N = 3 * L * L
        self.rng = np.random.default_rng(seed)
        v = self.rng.normal(size=(3, L, L, 3))
        self.S = v / np.linalg.norm(v, axis=-1, keepdims=True)

    def neighbour_sum(self, s):
        """Sum of the four neighbouring spins of every site of sublattice s."""
        A, B, C = self.S
        if s == 0:
            return B + _sh(B, -1, 0) + C + _sh(C, 0, -1)
        if s == 1:
            return A + _sh(A, 1, 0) + C + _sh(C, 1, -1)
        return A + _sh(A, 0, 1) + B + _sh(B, -1, 1)

    def energy(self):
        """Total energy (each bond counted once)."""
        e = sum(np.sum(self.S[s] * self.neighbour_sum(s)) for s in range(3))
        return float(0.5 * self.J * e)

    def _heat_bath(self, h, beta):
        hn = np.linalg.norm(h, axis=-1)
        bh = np.maximum(beta * hn, 1e-12)
        u = self.rng.random(hn.shape)
        c = np.clip(1.0 + np.log(1.0 - u * (1.0 - np.exp(-2.0 * bh))) / bh, -1.0, 1.0)
        s_ = np.sqrt(1.0 - c * c)
        phi = 2 * np.pi * self.rng.random(hn.shape)
        z = h / np.maximum(hn, 1e-12)[..., None]
        a = np.where(np.abs(z[..., :1]) < 0.9, np.array([1.0, 0, 0]), np.array([0, 1.0, 0]))
        x = np.cross(z, a); x /= np.linalg.norm(x, axis=-1, keepdims=True)
        y = np.cross(z, x)
        return c[..., None] * z + (s_ * np.cos(phi))[..., None] * x + (s_ * np.sin(phi))[..., None] * y

    def sweep(self, T, n_overrelax=3):
        """One heat-bath sweep followed by n_overrelax over-relaxation sweeps (energy-conserving
        reflections of each spin about its local field, which speed up decorrelation)."""
        beta = 1.0 / T
        for s in range(3):
            h = -self.J * self.neighbour_sum(s)          # energy of spin = -S . h
            self.S[s] = self._heat_bath(h, beta)
        for _ in range(n_overrelax):
            for s in range(3):
                h = self.neighbour_sum(s)
                hh = np.maximum(np.sum(h * h, -1, keepdims=True), 1e-12)
                self.S[s] = 2 * np.sum(self.S[s] * h, -1, keepdims=True) * h / hh - self.S[s]

    # ------------------------------------------------------------ structure factor
    def structure_factor(self, n_zones=2):
        """Equal-time S(q) = (1/N) |sum_r S_r e^{i q.r}|^2 on the grid q = (m b1 + n b2)/L,
        -n_zones*L <= m, n < n_zones*L (extended zones). Returns (qx, qy, Sq)."""
        L = self.L
        F = np.fft.fft2(self.S, axes=(1, 2))              # F[s, m, n, comp], with e^{-i q.R}
        m = np.arange(-n_zones * L, n_zones * L)
        M, Nn = np.meshgrid(m, m, indexing="ij")
        B1 = 2 * np.pi * np.array([1.0, -1 / np.sqrt(3)])
        B2 = 2 * np.pi * np.array([0.0, 2 / np.sqrt(3)])
        q = (M[..., None] * B1 + Nn[..., None] * B2) / L
        tot = 0
        for s in range(3):
            phase = np.exp(-1j * (q @ R_SUB[s]))
            tot = tot + F[s][M % L, Nn % L] * phase[..., None]
        Sq = np.sum(np.abs(tot) ** 2, axis=-1) / self.N
        return q[..., 0], q[..., 1], Sq

    @staticmethod
    def flat_band_theory(qx, qy):
        """T -> 0 prediction for the pattern of S(q): the weight |sum_s v_s(q)|^2 of the lowest, flat
        band v(q) of the interaction matrix J_ss'(q) = sum_bonds cos(q . delta). In the ground states
        every triangle has zero total spin, and only the flat band survives; it produces the bow-tie
        'pinch points'. Normalized so that its average equals 1 (the sum rule of S(q))."""
        q = np.stack([qx, qy], -1)
        cab = 2 * np.cos(q @ (A1 / 2))
        cac = 2 * np.cos(q @ (A2 / 2))
        cbc = 2 * np.cos(q @ ((A2 - A1) / 2))
        Jq = np.zeros(qx.shape + (3, 3))
        Jq[..., 0, 1] = Jq[..., 1, 0] = cab
        Jq[..., 0, 2] = Jq[..., 2, 0] = cac
        Jq[..., 1, 2] = Jq[..., 2, 1] = cbc
        w, v = np.linalg.eigh(Jq)               # ascending: v[..., :, 0] is the flat band (eigenvalue -2)
        flat = np.abs(v[..., :, 0].sum(-1)) ** 2
        return flat / flat.mean()
