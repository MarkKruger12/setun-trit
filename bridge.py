"""Run ternary_testbench.py unchanged, check it exactly, and add the physical trit.

1. Your Monte Carlo (same defaults and seed), plot saved to testbench.png.
2. Exact adder accuracy: `depth` noise stages is the matrix power P^depth.
3. Noise matrix measured from the physical trit in trit.py.
Run:  python bridge.py
"""
from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import ternary_testbench as tb
import trit

HERE = Path(__file__).parent
DEPTH = 8


def channel_adjacent(p):
    """The physical trit's errors: one well at a time, never -1 <-> +1 directly."""
    return tb.validate_stochastic(np.array(
        [[1 - p, p, 0], [p / 2, 1 - p, p / 2], [0, p, 1 - p]]))


def exact_accuracy(P, depth=DEPTH):
    """Probability the adder output survives noisy inputs, all 27 x 27 cases.

    carry*3 + sum is unique per output, so correct means the input total is kept.
    """
    Q = np.linalg.matrix_power(P, depth)
    return sum(Q[a, x] * Q[b, y] * Q[c, z]
               for a, b, c, x, y, z in product(range(3), repeat=6)
               if a + b + c == x + y + z) / 27


def measured_matrix(temp, tau, n=40_000, burn=10.0, dt=0.02, seed=3):
    """Transition probabilities of the simulated trit over one stage of length tau."""
    rng = np.random.default_rng(seed)
    start = np.repeat(trit.STATES, n)
    x = start.astype(float)
    p = np.sqrt(temp) * rng.standard_normal(start.size)
    for i in range(int((burn + tau) / dt)):
        x, p = trit.step(x, p, dt, trit.GAMMA, temp=temp, rng=rng)
        if i + 1 == int(burn / dt):
            before = trit.read(x)
    after = trit.read(x)
    return np.array([[np.mean(after[before == a] == b) for b in trit.STATES]
                     for a in trit.STATES])


def main():
    rates = np.linspace(0.0, 0.15, 7)

    print("1. Your testbench, unchanged (10,000 samples, seed 42)")
    rows = tb.run_benchmark(rates=rates, depth=DEPTH, n_samples=10_000)
    tb.print_table(rows)
    plt.show = lambda: plt.savefig(HERE / "testbench.png", dpi=130)
    tb.plot_results(rows, depth=DEPTH)

    print("\n2. Exact adder accuracy, no sampling (depth 8)")
    print("  rate | symmetric |   drift | physical | largest gap, your MC")
    for row in rows:
        s = exact_accuracy(tb.channel_symmetric_flip(row.rate))
        d = exact_accuracy(tb.channel_polarity_drift(row.rate, bias=0.25))
        a = exact_accuracy(channel_adjacent(row.rate))
        gap = max(abs(s - row.sym_acc), abs(d - row.drift_acc))
        print(f" {row.rate:5.3f} | {s:9.4f} | {d:7.4f} | {a:8.4f} | {gap:.4f}")
    print(f"  chance floor (inputs fully scrambled): {141 / 729:.4f}")

    print("\n3. Measured from the physical trit (barrier = 5 kT, stage = 40)")
    np.set_printoptions(precision=4, suppress=True)
    print("   rows = from -1, 0, +1; columns = to -1, 0, +1")
    print(measured_matrix(trit.BARRIER / 5, 40.0))


if __name__ == "__main__":
    main()
