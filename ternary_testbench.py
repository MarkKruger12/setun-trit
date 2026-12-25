"""
Balanced ternary (-1, 0, +1) logic gates & three-state noise testbench.
Local-first: NumPy + Matplotlib only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
import numpy as np
import matplotlib.pyplot as plt

TRITS = np.array([-1, 0, 1], dtype=np.int8)
IDX = {-1: 0, 0: 1, 1: 2}


# ---------------------------------------------------------------------------
# 1. Balanced Ternary Logic Gates
# ---------------------------------------------------------------------------

def t_not(a: int) -> int:
    return -a


def t_min(a: int, b: int) -> int:
    return min(a, b)


def t_max(a: int, b: int) -> int:
    return max(a, b)


def t_consensus(a: int, b: int) -> int:
    """Returns a if a == b, else 0 (null/indeterminate)."""
    return a if a == b else 0


def t_sum_mod3_balanced(a: int, b: int, c_in: int = 0) -> tuple[int, int]:
    """
    Balanced ternary full adder returning (sum_trit, carry_out) in {-1, 0, +1}^2.
    Invariant: carry_out * 3 + sum_trit == a + b + c_in.
    """
    total = int(a) + int(b) + int(c_in)
    # Map integer sum into balanced representation
    carry = 0
    if total > 1:
        carry = 1
        total -= 3
    elif total < -1:
        carry = -1
        total += 3
    return total, carry


# ---------------------------------------------------------------------------
# 2. Three-State Classical Noise Channels (3x3 Markov Matrices)
# ---------------------------------------------------------------------------

def validate_stochastic(P: np.ndarray, tol: float = 1e-12) -> np.ndarray:
    P = np.asarray(P, dtype=np.float64)
    if P.shape != (3, 3):
        raise ValueError(f"Expected 3x3 matrix, got {P.shape}")
    if np.any(P < -tol) or not np.allclose(P.sum(axis=1), 1.0, atol=tol):
        raise ValueError("Matrix must be row-stochastic with non-negative entries.")
    return P


def channel_symmetric_flip(p: float) -> np.ndarray:
    """Symmetric trit error: stays with 1-p, splits p/2 across the other two states."""
    off = p / 2.0
    P = np.full((3, 3), off, dtype=np.float64)
    np.fill_diagonal(P, 1.0 - p)
    return validate_stochastic(P)


def channel_polarity_drift(p_decay: float, bias: float = 0.0) -> np.ndarray:
    """
    Asymmetric drift: outer states (-1, +1) decay toward 0 at rate p_decay,
    with optional directional bias in [-1, 1] shifting residual errors.
    """
    p_decay = float(np.clip(p_decay, 0.0, 1.0))
    bias = float(np.clip(bias, -1.0, 1.0))
    P = np.zeros((3, 3), dtype=np.float64)

    # From -1
    P[0, 0] = 1.0 - p_decay
    P[0, 1] = p_decay * (1.0 - 0.5 * max(0.0, bias))
    P[0, 2] = 1.0 - P[0, 0] - P[0, 1]

    # From 0 (slight thermal jitter)
    jitter = 0.25 * p_decay
    P[1, 1] = 1.0 - jitter
    P[1, 0] = jitter * (0.5 - 0.25 * bias)
    P[1, 2] = jitter - P[1, 0]

    # From +1
    P[2, 2] = 1.0 - p_decay
    P[2, 1] = p_decay * (1.0 - 0.5 * max(0.0, -bias))
    P[2, 0] = 1.0 - P[2, 2] - P[2, 1]

    # Clamp tiny floating-point rounding before renormalization
    P = np.clip(P, 0.0, None)
    P /= P.sum(axis=1, keepdims=True)
    return validate_stochastic(P)


def apply_classical_channel(trits: np.ndarray, P: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = np.empty_like(trits)
    for flat_idx, val in np.ndenumerate(trits):
        row = P[IDX[int(val)]]
        choice = rng.choice(3, p=row)
        out[flat_idx] = TRITS[choice]
    return out


# ---------------------------------------------------------------------------
# 3. Qutrit Kraus Decoherence (Phase-Damping / Dephasing Comparison)
# ---------------------------------------------------------------------------

def qutrit_dephasing_fidelity(gamma: float, depth: int) -> float:
    """
    Analytic coherence retention for an equal superposition |psi> = (|-1> + |0> + |+1>)/sqrt(3)
    under per-layer phase-damping Kraus operators with parameter gamma in [0, 1].
    Off-diagonal coherences decay by (1 - gamma)**(depth / 2) per step in amplitude.
    """
    gamma = float(np.clip(gamma, 0.0, 1.0))
    # Diagonal populations stay 1/3; off-diagonals shrink by sqrt(1 - gamma) per layer
    decay = (1.0 - gamma) ** (0.5 * depth)
    # Fidelity <psi| rho |psi> = 1/3 + (2/3) * decay
    return (1.0 + 2.0 * decay) / 3.0


# ---------------------------------------------------------------------------
# 4. Benchmark: Noisy Balanced Ternary Full Adder
# ---------------------------------------------------------------------------

@dataclass
class BenchRow:
    rate: float
    sym_acc: float
    drift_acc: float
    qutrit_fid: float


def run_benchmark(
    rates: np.ndarray,
    depth: int = 8,
    n_samples: int = 20_000,
    seed: int = 42,
) -> list[BenchRow]:
    rng = np.random.default_rng(seed)
    rows: list[BenchRow] = []

    for r in rates:
        P_sym = channel_symmetric_flip(float(r))
        P_drift = channel_polarity_drift(float(r), bias=0.25)

        a = rng.choice(TRITS, size=n_samples)
        b = rng.choice(TRITS, size=n_samples)
        c_in = rng.choice(TRITS, size=n_samples)

        expected_s = np.empty(n_samples, dtype=np.int8)
        expected_c = np.empty(n_samples, dtype=np.int8)
        for i in range(n_samples):
            expected_s[i], expected_c[i] = t_sum_mod3_balanced(int(a[i]), int(b[i]), int(c_in[i]))

        # Apply `depth` cascaded noise stages to inputs
        a_sym, b_sym, c_sym = a.copy(), b.copy(), c_in.copy()
        a_drf, b_drf, c_drf = a.copy(), b.copy(), c_in.copy()
        for _ in range(depth):
            a_sym = apply_classical_channel(a_sym, P_sym, rng)
            b_sym = apply_classical_channel(b_sym, P_sym, rng)
            c_sym = apply_classical_channel(c_sym, P_sym, rng)

            a_drf = apply_classical_channel(a_drf, P_drift, rng)
            b_drf = apply_classical_channel(b_drf, P_drift, rng)
            c_drf = apply_classical_channel(c_drf, P_drift, rng)

        sym_ok = 0
        drf_ok = 0
        for i in range(n_samples):
            s1, c1 = t_sum_mod3_balanced(int(a_sym[i]), int(b_sym[i]), int(c_sym[i]))
            s2, c2 = t_sum_mod3_balanced(int(a_drf[i]), int(b_drf[i]), int(c_drf[i]))
            if s1 == expected_s[i] and c1 == expected_c[i]:
                sym_ok += 1
            if s2 == expected_s[i] and c2 == expected_c[i]:
                drf_ok += 1

        rows.append(
            BenchRow(
                rate=float(r),
                sym_acc=sym_ok / n_samples,
                drift_acc=drf_ok / n_samples,
                qutrit_fid=qutrit_dephasing_fidelity(float(r), depth),
            )
        )
    return rows


def print_table(rows: list[BenchRow]) -> None:
    print(f"{'rate':>6} | {'sym_adder_acc':>13} | {'drift_adder_acc':>15} | {'qutrit_fid':>10}")
    print("-" * 55)
    for row in rows:
        print(
            f"{row.rate:6.3f} | {row.sym_acc:13.4f} | {row.drift_acc:15.4f} | {row.qutrit_fid:10.4f}"
        )


def plot_results(rows: list[BenchRow], depth: int) -> None:
    rates = [row.rate for row in rows]
    plt.figure(figsize=(8, 4.5), facecolor="white")
    plt.plot(rates, [row.sym_acc for row in rows], "o-", color="black", label="Symmetric flip adder acc")
    plt.plot(rates, [row.drift_acc for row in rows], "s--", color="dimgray", label="Biased drift adder acc")
    plt.plot(rates, [row.qutrit_fid for row in rows], "^:", color="black", label="Qutrit dephasing fidelity")
    plt.title(f"Balanced Ternary Noise Sweep (depth={depth})")
    plt.xlabel("Per-stage error rate")
    plt.ylabel("Accuracy / Fidelity")
    plt.ylim(0.0, 1.05)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    rates = np.linspace(0.0, 0.15, 7)
    depth = 8
    results = run_benchmark(rates=rates, depth=depth, n_samples=10_000)
    print_table(results)
    plot_results(results, depth=depth)
