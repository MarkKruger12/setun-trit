"""Real-cell adapter for bias_sweep.py, backed by setun_circuit.simulate.

Margins, all fractions, > 0 passes:
  write    largest fractional error in any ONE of supply, bias, coercivity, input
           turns, load turns, data pulse or strobe pulse with src -> dst still right
  hold     the same for keeping a state (no data or strobe)
  disturb  for 0: largest stray part-set (of a full core swing) that dies out
           for +-1: largest loss of set that is still restored
The Setun logic cell has no half-select line, so "disturb" is this restore test.
Margins are found by bisection, which assumes one pass/fail edge in each direction.

Run:  python setun_adapter.py
"""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

import bias_sweep as bs
import setun_circuit as sc

PERTURB = ("Fp", "Vsum", "Fc", "Ny", "Nn", "data", "strobe")
DATA, STROBE = 0.5, 1.0                    # outside write sources, ampere-turns
BIASES = np.linspace(1.0, 2.6, 17)         # the harness's own grid
CLOCKS = (100_000.0, 200_000.0)            # harness default, then Setun's clock
ITER, TOP, STEP = 5, 0.5, 0.02
OPS = ([(s, d, True) for s, d in bs.ALL_WRITE_PAIRS]
       + [(s, s, False) for s in bs.TRITS])
WORKERS = 6


def key(bias_v, clock_hz):
    return round(float(bias_v), 3), float(clock_hz)


def run(cases, steps):
    """cases: (bias, khz, old, new, writing, name, factor) -> pass/fail array."""
    rows = []
    for v, khz, old, new, writing, name, factor in cases:
        row = dict(sc.NOM, Vsum=v, khz=khz)
        data, strobe = (DATA, STROBE) if writing else (0.0, 0.0)
        if name == "data":
            data *= factor
        elif name == "strobe":
            strobe *= factor
        elif name:
            row[name] *= factor
        rows.append((row, old, new, data, strobe))
    p = {k: np.array([r[0][k] for r in rows], float) for k in sc.NOM}
    write = tuple(np.array([r[i] for r in rows]) for i in (2, 3, 4))
    return sc.simulate(p, np.array([r[1] for r in rows]), steps=steps, write=write)["ok"]


def margins(points, steps=250):
    """points: list of (bias_v, clock_hz). Returns {key: dict of margins}."""
    # one entry per (point, operation, perturbed value, direction)
    tries = [(i, j, name, sign)
             for i in range(len(points)) for j, (_, _, writing) in enumerate(OPS)
             for name in (PERTURB if writing else PERTURB[:5]) for sign in (-1, 1)]

    def case(i, j, name, factor):
        v, hz = points[i]
        return (v, hz / 1e3, *OPS[j], name, factor)

    nominal = run([case(i, j, None, 1.0) for i in range(len(points))
                   for j in range(len(OPS))], steps).reshape(len(points), len(OPS))
    lo, hi = np.zeros(len(tries)), np.full(len(tries), TOP)
    for _ in range(ITER):
        mid = 0.5 * (lo + hi)
        ok = run([case(i, j, n, 1 + s * m) for (i, j, n, s), m in zip(tries, mid)], steps)
        lo, hi = np.where(ok, mid, lo), np.where(ok, hi, mid)
    worst = np.full((len(points), len(OPS)), TOP)
    for (i, j, _, _), m in zip(tries, lo):
        worst[i, j] = min(worst[i, j], m)
    worst = np.where(nominal, np.maximum(worst, 0.001), -TOP / 2**ITER)

    levels = np.round(np.arange(STEP, 1.0, STEP), 2)
    p, trit = sc.batch([dict(Vsum=v, khz=hz / 1e3) for v, hz in points
                        for _ in levels], states=(1,))
    final = sc.simulate(p, trit, steps=steps, partial=np.tile(levels, len(points)))["final"]
    grows = (final > 0.7).reshape(len(points), levels.size)

    table = {}
    for i, (v, hz) in enumerate(points):
        threshold = float(levels[grows[i]].min()) if grows[i].any() else 1.0
        rest, held = max(threshold - STEP, 0.0), 1.0 - threshold
        table[key(v, hz)] = dict(
            write={(s, d): float(worst[i, j]) for j, (s, d, w) in enumerate(OPS) if w},
            hold={s: float(worst[i, j]) for j, (s, _, w) in enumerate(OPS) if not w},
            disturb={-1: held, 0: rest, 1: held})   # -1 mirrors +1 in the nominal cell
    return table


class RealCell:
    def __init__(self, table):
        self.table = table

    def write_margin(self, src, dst, bias_v, clock_hz):
        return self.table[key(bias_v, clock_hz)]["write"][(src, dst)]

    def disturb_margin(self, state, bias_v, clock_hz):
        return self.table[key(bias_v, clock_hz)]["disturb"][state]

    def hold_margin(self, state, bias_v, clock_hz):
        return self.table[key(bias_v, clock_hz)]["hold"][state]


def main():
    points = [(float(b), hz) for hz in CLOCKS for b in BIASES]
    table = {}
    with ProcessPoolExecutor(WORKERS) as pool:
        for part in pool.map(margins, [points[i::WORKERS] for i in range(WORKERS)]):
            table.update(part)
    cell, out = RealCell(table), Path(__file__).parent / "runs" / "setun_bias_sweep"
    chosen = []
    for hz in CLOCKS:
        results = bs.sweep_bias_operating_window(cell, BIASES, clock_hz=hz)
        print(f"\n=== {hz / 1e3:.0f} kHz ===")
        bs.print_sweep_report(results)
        bs.save_sweep_artifacts(results, out / f"{hz / 1e3:.0f}kHz")
        best = bs.select_best_baseline(results)
        if best is None:
            print("No feasible bias point.")
        else:
            chosen.append((best, hz))

    with ProcessPoolExecutor(WORKERS) as pool:
        finer = list(pool.map(partial(margins, steps=500),
                              [[(best.bias_v, hz)] for best, hz in chosen]))
    for (best, hz), fine in zip(chosen, finer):
        check = bs.sweep_bias_operating_window(RealCell(fine), [best.bias_v], clock_hz=hz)[0]
        print(f"\nBest at {hz / 1e3:.0f} kHz: {best.bias_v:.2f} V, worst margin "
              f"{best.worst_overall_margin:.3f}; at half the time step "
              f"{check.worst_overall_margin:.3f}, writes {check.writes_passed}/9")
        row = table[key(best.bias_v, hz)]
        print("  write margins: " + "  ".join(f"{s:+d}>{d:+d} {m:.3f}"
                                             for (s, d), m in row["write"].items()))
        print("  hold margins:  " + "  ".join(f"{s:+d} {m:.3f}" for s, m in row["hold"].items()))


if __name__ == "__main__":
    main()
