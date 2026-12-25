"""A trit: one particle in a three-well potential, balanced ternary -1, 0, +1.

    H(x, p) = p^2/2 + V(x),     V(x) = x^2 (x^2 - 1)^2

SET UP    write s : add a clamp k/2 (x - s)^2 with damping, wait, release
OPERATE   hold    : nothing powered, barriers of 4/27 keep the state
          read    : thresholds at the barrier tops x = +-1/sqrt(3)
CLEAN UP  reset   : write 0

This is a model and its simulation, not a built device.
Run:  python trit.py          (writes trit.png next to this file)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

STATES = (-1, 0, 1)
BARRIER_X = 1 / np.sqrt(3)
BARRIER = 4 / 27
K, GAMMA, T_WRITE = 4.0, 3.0, 8.0      # design point (checked by the sweep below)


def V(x):
    return x * x * (x * x - 1) ** 2


def dV(x):
    return 6 * x**5 - 8 * x**3 + 2 * x


def energy(x, p):
    return 0.5 * p * p + V(x)


def read(x):
    return np.where(x > BARRIER_X, 1, np.where(x < -BARRIER_X, -1, 0))


def step(x, p, dt, gamma, k=0.0, s=0.0, temp=0.0, rng=None):
    """One BAOAB Langevin step (velocity Verlet when gamma = temp = 0)."""
    p = p - 0.5 * dt * (dV(x) + k * (x - s))
    x = x + 0.5 * dt * p
    c = np.exp(-gamma * dt)
    p = c * p
    if temp:
        p = p + np.sqrt(temp * (1 - c * c)) * rng.standard_normal(np.shape(x))
    x = x + 0.5 * dt * p
    p = p - 0.5 * dt * (dV(x) + k * (x - s))
    return x, p


class Trit:
    def __init__(self):
        self.x, self.p = 0.0, 0.0

    def write(self, s, k=K, gamma=GAMMA, t=T_WRITE, dt=0.01):
        if s not in STATES:
            raise ValueError("a trit is -1, 0 or +1")
        for _ in range(int(t / dt)):
            self.x, self.p = step(self.x, self.p, dt, gamma, k, s)

    def read(self):
        return int(read(self.x))

    def reset(self):
        self.write(0)


def write_time(k, gamma, n=300, t_max=40.0, dt=0.01, seed=1):
    """Shortest clamp time after which all 9 transitions are safely stored.

    'Safely stored' = released now, the particle is in the target well with
    H below the barrier, so it cannot leave. Returns None if never reached.
    """
    rng = np.random.default_rng(seed)
    start = np.repeat(STATES, 3 * n)
    target = np.tile(np.repeat(STATES, n), 3)
    x = start + rng.uniform(-0.12, 0.12, start.size)
    p = rng.uniform(-0.2, 0.2, start.size)
    last_bad = 0
    steps = int(t_max / dt)
    for i in range(1, steps + 1):
        x, p = step(x, p, dt, gamma, k, target)
        if not np.all((read(x) == target) & (energy(x, p) < BARRIER)):
            last_bad = i
    return None if last_bad == steps else (last_bad + 1) * dt


def retention(temp, t=200.0, n=4000, gamma=GAMMA, dt=0.02, seed=2):
    """Fraction of trits that have moved to another well by time t."""
    rng = np.random.default_rng(seed)
    start = np.repeat(STATES, n)
    x = start.astype(float)
    p = np.sqrt(temp) * rng.standard_normal(start.size)
    left = np.zeros(start.size, bool)
    for _ in range(int(t / dt)):
        x, p = step(x, p, dt, gamma, temp=temp, rng=rng)
        for s in STATES:                       # reached the core of another well
            left |= (start != s) & (np.abs(x - s) < 0.2)
    return {s: float(left[start == s].mean()) for s in STATES}


def basins(gamma, nx=420, np_=300, t=60.0, dt=0.02):
    xs, ps = np.linspace(-1.4, 1.4, nx), np.linspace(-1.0, 1.0, np_)
    x, p = np.meshgrid(xs, ps)
    for _ in range(int(t / dt)):
        x, p = step(x, p, dt, gamma)
    assert np.all(energy(x, p) < BARRIER), "not settled, raise t"
    return xs, ps, read(x)


def figure(path):
    ink, soft, grid = "#191919", "#666666", "#e7e7e7"
    fills = ["#84b9f3", "#efefef", "#f4a6a6"]            # -1, 0, +1 (diverging)
    cmap = matplotlib.colors.ListedColormap(fills)
    plt.rcParams.update({"font.family": "Segoe UI", "text.color": ink,
                         "axes.labelcolor": soft, "xtick.color": soft,
                         "ytick.color": soft, "axes.edgecolor": "#c2c2c2"})
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6), layout="constrained")

    x = np.linspace(-1.3, 1.3, 600)
    a = ax[0]
    a.plot(x, V(x), color=ink, lw=2)
    a.axhline(BARRIER, color=soft, lw=1, ls="--")
    a.text(0, BARRIER + 0.012, "barrier 4/27", color=soft, ha="center")
    for s, fc in zip(STATES, fills):
        a.plot(s, 0, "o", ms=12, mfc=fc, mec=ink)
        a.text(s, -0.035, f"{s:+d}" if s else "0", ha="center", fontsize=13)
    a.set(ylim=(-0.055, 0.4), xlabel="x", ylabel="V(x)", title="Three equal wells")
    a.grid(color=grid)

    for a, g, name in ((ax[1], 0.2, "Light damping: basins spiral"),
                       (ax[2], GAMMA, f"Design damping (gamma = {GAMMA:g})")):
        xs, ps, b = basins(g)
        a.imshow(b, origin="lower", aspect="auto", cmap=cmap, vmin=-1, vmax=1,
                 extent=(xs[0], xs[-1], ps[0], ps[-1]), interpolation="nearest")
        X, P = np.meshgrid(xs, ps)
        a.contour(X, P, energy(X, P), levels=[BARRIER], colors=ink, linewidths=1.2)
        for s in STATES:
            a.text(s, 0, f"{s:+d}" if s else "0", ha="center", va="center", fontsize=13)
        a.set(xlabel="x", ylabel="p", title=name)
    fig.suptitle("Trit: potential, and where each starting point (x, p) ends up "
                 "(black line: H = 4/27)")
    fig.savefig(path, dpi=130)


def main():
    print("1. Shortest write time, all 9 transitions (model time units)")
    gammas, ks = (1, 2, 3, 4, 6), (1, 2, 3, 4, 6)
    print("   k \\ gamma " + "".join(f"{g:>7}" for g in gammas))
    for k in ks:
        row = [write_time(k, g) for g in gammas]
        print(f"   {k:>9} " + "".join(f"{'-' if r is None else format(r, '.1f'):>7}"
                                       for r in row))

    print("\n2. Clamp strength threshold (heavy damping, long wait; theory k > 2/3)")
    for k in (0.55, 0.62, 0.72, 0.85):
        r = write_time(k, 6.0, n=50, t_max=400.0, dt=0.02)
        print(f"   k = {k:<5} {'all 9 written' if r else 'FAILS'}")

    print(f"\n3. Design point k={K:g}, gamma={GAMMA:g}, t={T_WRITE:g}: write then read")
    trit, good = Trit(), 0
    for a in STATES:
        for b in STATES:
            trit.write(a)
            trit.write(b)
            good += trit.read() == b
    trit.reset()
    print(f"   {good}/9 correct, after reset reads {trit.read()}")

    print("\n4. Retention with noise, fraction moved by t = 200")
    for ratio in (5, 7):
        r = retention(BARRIER / ratio)
        print(f"   barrier = {ratio} kT:  " +
              "   ".join(f"state {s:+d}: {v:.1%}" for s, v in r.items()))

    print("\n5. Erase floor (Landauer), 300 K: "
          f"kT ln 3 = {1.380649e-23 * 300 * np.log(3):.3e} J per trit")

    out = Path(__file__).with_name("trit.png")
    figure(out)
    print(f"\nFigure: {out.name}")


if __name__ == "__main__":
    main()
