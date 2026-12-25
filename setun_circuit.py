"""Time-domain circuit model of the bare Setun trit cell.

One cell = 2 cores (P, M), 2 diodes, a shared input winding (P aiding, M
opposing). Output wire 1 comes from P, wire 2 from M. Each core has only two
states, rest and set: +1 = P set, -1 = M set, 0 = both at rest. Two cells are
wired in a ring on opposite clock phases, so a trit circulates and has to
rebuild itself every half period.

Each coupling loop, when its diode conducts (i > 0):
    e(sending load winding) = E + Vdiode + R*i + e(receiving input windings)
Core: flux moves only above the coercive ampere-turns Fc, at a rate
proportional to the excess, and stops at saturation, plus a small reversible part.

My own solver, not SPICE, and not a measured device. See NOM for what is sourced.
Run:  python setun_circuit.py          (writes setun_cell.png)
      python setun_circuit.py --scan   (bias trade-off)
"""
import sys
from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NOM = dict(
    # from Brusentsov's paper
    Nn=54, Ny=10,      # load and input turns (the later Setun-70 element)
    Fp=3.0,            # supply ampere-turns (original Setun)
    khz=200.0,         # clock (original Setun)
    # assumed here: typical small square-loop ferrite and drive, NOT from the paper
    Fc=0.25,           # coercive ampere-turns
    Sf=0.33,           # switching constant, ampere-turn * microsecond
    flux=1.2e-7,       # full flux swing, Wb (3 x 2.2 x 0.6 mm core)
    chi=0.033,         # reversible flux per ampere-turn (of the +-1 swing)
    Vsum=2.2,          # bias E plus diode drop, volts; picked by --scan
    R=2.0,             # loop resistance, ohms
    width=0.6,         # supply pulse width, fraction of the clock period
    rise=0.3,          # supply pulse edge, microseconds
    # imperfections, zero in the nominal cell
    skew=0.0,          # error in cell B's clock phase, fraction of a period
    dV=0.0,            # extra volts in the wire-2 loop only (diode mismatch)
    mFc=1.0,           # coercivity of core M relative to core P
)
STATES = (1, 0, -1)


def pulse(t, width, edge):
    """Trapezoid of unit height from t = 0 to width (t in clock periods)."""
    return np.where((t >= 0) & (t < width), np.clip(np.minimum(t, width - t) / edge, 0, 1), 0.0)


def simulate(p, trit, periods=20, steps=250, record=False, write=None, partial=None):
    """p: dict of arrays; trit: array of start states.

    write = (new_trit, data_AT, strobe_AT): at period 4, block the ring and put
            new_trit in from ideal outside sources.
    partial = array: start core P of cell A this fraction of the way to set.
    """
    n = trit.size
    dt = 1 / (p["khz"] * 1e3) / steps
    edge = p["rise"] * p["khz"] * 1e-3         # edge as a fraction of the period
    irr = -np.ones((2, 2, n))                  # [cell, core, batch], -1 = at rest
    irr[0, 0] = np.where(trit == 1, 1.0, -1.0)
    irr[0, 1] = np.where(trit == -1, 1.0, -1.0)
    if partial is not None:
        irr[0, 0] = 2 * partial - 1
    tot, cur = irr.copy(), np.zeros((2, 2, n))
    last = trit if write is None else write[0]
    want = np.stack([np.where(last == 1, 1, -1), np.where(last == -1, 1, -1)])
    first_check = 0 if write is None else 6 * steps
    ok, level, trace = np.ones(n, bool), np.ones(n), []
    half = p["flux"] / 2
    energy, counted = np.zeros(n), periods - periods // 2
    Fc =np.stack([p["Fc"], p["Fc"] * p["mFc"]])
    Vsum = np.stack([p["Vsum"], p["Vsum"] + p["dV"]])
    at_b = np.rint((0.5 + p["skew"]) * steps).astype(int) - 1

    def flux_after(F, k, c):
        excess = np.maximum(np.abs(F) - Fc[c], 0) * np.sign(F)
        new = np.clip(irr[k, c] + dt * 2 * excess / (p["Sf"] * 1e-6), -1, 1)
        return new, new + p["chi"] * F

    for step in range(periods * steps):
        frac = step / steps
        phase = frac % 1.0
        drive = (pulse(phase, p["width"], edge) * p["Fp"],
                 pulse((phase - 0.5 - p["skew"]) % 1.0, p["width"], edge) * p["Fp"])
        ext = np.zeros((2, 2, n))
        if write is not None:
            new_trit, data, strobe = write
            ext[1] = -strobe * pulse(frac - 4.0, p["width"], edge)
            ext[0, 0] = data * new_trit * pulse(frac - 4.5, p["width"], edge)
            ext[0, 1] = -ext[0, 0]

        def mmf(k, c):
            other = 1 - k
            signal = p["Ny"] * (cur[other, 0] - cur[other, 1]) * (1 - 2 * c)
            return signal + ext[k, c] - drive[k] + p["Nn"] * cur[k, c]

        for k in (0, 1):
            for c in (0, 1):
                r, pol = 1 - k, 1 - 2 * c

                def surplus(i):
                    cur[k, c] = i
                    e_send = -p["Nn"] * half * (flux_after(mmf(k, c), k, c)[1] - tot[k, c]) / dt
                    e_recv = pol * p["Ny"] * half * (
                        (flux_after(mmf(r, 0), r, 0)[1] - tot[r, 0])
                        - (flux_after(mmf(r, 1), r, 1)[1] - tot[r, 1])) / dt
                    return e_send - Vsum[c] - p["R"] * i - e_recv

                on = surplus(np.zeros(n)) > 0
                if on.any():
                    lo, hi = np.zeros(n), np.full(n, 0.5)
                    for _ in range(17):
                        mid = 0.5 * (lo + hi)
                        more = surplus(mid) > 0
                        lo, hi = np.where(more, mid, lo), np.where(more, hi, mid)
                    cur[k, c] = np.where(on, lo, 0.0)
                else:
                    cur[k, c] = 0.0
        new = [[flux_after(mmf(k, c), k, c) for c in (0, 1)] for k in (0, 1)]
        for k in (0, 1):
            if step >= (periods - counted) * steps:     # work done by the pulse supply
                energy -= drive[k] * half * sum(new[k][c][1] - tot[k, c] for c in (0, 1))
            for c in (0, 1):
                irr[k, c], tot[k, c] = new[k][c]
        if record:
            trace.append((drive[0][0], drive[1][0], cur[0, 0, 0] * 1e3,
                          cur[1, 0, 0] * 1e3, irr[0, 0, 0], irr[1, 0, 0]))
        # just before a cell's supply pulse, it must hold the trit
        if step >= first_check:
            for cell, due in ((1, step % steps == at_b),
                              (0, np.full(n, step % steps == steps - 1))):
                if due.any():
                    ok &= ~due | ((irr[cell] > 0) == (want > 0)).all(axis=0)
                    level = np.where(due, np.minimum(level, (irr[cell] * want).min(axis=0)), level)
    return dict(ok=ok & (level >= 0.7), level=level, trace=np.array(trace),
                final=irr[0, 0].copy(), energy=energy / counted)


def batch(cases, states=STATES):
    """cases: list of dicts of overrides; each is run once per start state."""
    rows = [{**NOM, **case} for case in cases]
    p = {key: np.repeat([row[key] for row in rows], len(states)).astype(float) for key in NOM}
    return p, np.tile(states, len(cases))


SWEEPS = [
    ("Vsum", "bias + diode drop, V", (0.4, 0.8, 1.2, 1.6, 2.0, 2.4, 2.8, 3.2)),
    ("dV", "diode mismatch, V", (-1.2, -0.8, -0.4, 0.0, 0.4, 0.8, 1.2)),
    ("Fp", "supply ampere-turns", (2.0, 2.5, 2.75, 3.0, 3.5, 4.0, 5.0)),
    ("khz", "clock, kHz", (50, 100, 150, 200, 250, 300, 400)),
    ("width", "pulse width, of period", (0.3, 0.4, 0.5, 0.6, 0.7, 0.8)),
    ("rise", "pulse edge, us", (0.05, 0.1, 0.3, 0.5, 0.8, 1.2)),
    ("skew", "phase error, of period", (-0.2, -0.1, -0.05, 0.0, 0.05, 0.1, 0.2)),
    ("Fc", "coercive ampere-turns", (0.15, 0.2, 0.25, 0.28, 0.3, 0.35)),
    ("mFc", "core M / core P coercivity", (0.6, 0.8, 1.0, 1.2, 1.4)),
    ("Nn", "load turns", (40, 48, 54, 60, 70)),
    ("Ny", "input turns", (6, 8, 10, 12, 15)),
    ("chi", "reversible flux", (0.01, 0.033, 0.07, 0.1)),
]


def sweep(steps):
    cases = [{key: v} for key, _, values in SWEEPS for v in values]
    p, trit = batch(cases)
    return simulate(p, trit, steps=steps)["ok"].reshape(len(cases), 3).all(axis=1)


def write_test(data, strobe):
    pairs = list(product(STATES, repeat=2))
    p, _ = batch([{}] * len(pairs), states=(0,))
    old = np.array([a for a, _ in pairs])
    new = np.array([b for _, b in pairs])
    return int(simulate(p, old, write=(new, data, strobe))["ok"].sum())


def restore_threshold():
    """Smallest part-set core (0..1, steps of 0.02) that grows into a full +1."""
    part = np.round(np.arange(0.02, 1.0, 0.02), 2)
    p, trit = batch([{}] * part.size, states=(1,))
    final = simulate(p, trit, partial=part)["final"]
    return float(part[final > 0.7].min())


def bias_scan():
    """Why the bias is 2.2 V: writing, disturb rejection and tolerance pull apart."""
    print("\nBias trade-off (all other values nominal)")
    chosen = NOM["Vsum"]
    for v in (1.6, 1.8, 2.0, 2.2, 2.4):
        NOM["Vsum"] = v
        ok = sweep(250)
        print(f"  {v} V: writes {write_test(0.5, 1.0)}/9   restore threshold "
              f"{restore_threshold():.2f}   tolerance cases passed {int(ok.sum())}/{ok.size}")
    NOM["Vsum"] = chosen


def figure(trace, path, steps=250):
    ink, soft, blue, orange = "#191919", "#666666", "#257de0", "#f47230"
    plt.rcParams.update({"font.family": "Segoe UI", "text.color": ink,
                         "axes.labelcolor": soft, "xtick.color": soft,
                         "ytick.color": soft, "axes.edgecolor": "#c2c2c2"})
    part = trace[: 3 * steps]
    t = np.arange(len(part)) * 5.0 / steps
    fig, ax = plt.subplots(3, 1, figsize=(10, 6.6), sharex=True, layout="constrained")
    for a, (first, label) in zip(ax, ((0, "supply, ampere-turns"),
                                      (2, "wire 1 current, mA"),
                                      (4, "core P state (-1 rest, +1 set)"))):
        a.plot(t, part[:, first], color=blue, lw=2, label="cell A")
        a.plot(t, part[:, first + 1], color=orange, lw=2, label="cell B")
        a.set_ylabel(label)
        a.grid(color="#e7e7e7")
    ax[0].legend(loc="upper right", frameon=False, ncols=2)
    ax[0].set_title("Setun cell pair carrying +1 (modelled; core values assumed)")
    ax[2].set_xlabel("time, microseconds (200 kHz clock)")
    fig.savefig(path, dpi=130)


def main():
    p, trit = batch([{}])
    run = simulate(p, trit, record=True)
    print("BASELINE: classic two-core Setun cell, pair in a ring (modelled, not measured)")
    print("  " + " ".join(f"{k}={v}" for k, v in NOM.items()))
    print("\nNominal cell pair, 20 clock periods")
    for s, good, lv, e in zip(STATES, run["ok"], run["level"], run["energy"]):
        print(f"  {s:+d}: {'holds' if good else 'FAILS'}   worst core level {lv:.2f} of 1.00"
              f"   supply energy {e * 1e6:.3f} uJ per clock")
    out = Path(__file__).with_name("setun_cell.png")
    figure(run["trace"], out)

    print("\nWrite any trit over any trit (ideal outside sources), out of 9")
    print(f"  data 0.5 AT, strobe 1.0 AT: {write_test(0.5, 1.0)}/9")
    for d in (0.2, 0.3, 0.4, 0.75, 1.5):
        print(f"  data {d} AT, strobe 1.0 AT: {write_test(d, 1.0)}/9")
    for s in (0.1, 0.25, 0.5, 2.0):
        print(f"  data 0.5 AT, strobe {s} AT: {write_test(0.5, s)}/9")

    print("\nDisturb and restore: core P starts part-way set; where does it end up?")
    part = np.round(np.arange(0.05, 1.0, 0.05), 2)
    p, trit = batch([{}] * part.size, states=(1,))
    final = simulate(p, trit, partial=part)["final"]
    end = np.where(final > 0.7, "+1", np.where(final < -0.7, "0", "stuck"))
    print("  " + "  ".join(f"{a:.2f}>{b}" for a, b in zip(part, end)))

    print("\nOne value changed at a time; +1, 0 and -1 must all hold")
    ok, fine = sweep(250), sweep(500)
    at = 0
    for _, name, values in SWEEPS:
        marks = "  ".join(f"{v}:{'ok' if ok[at + i] else 'x'}" for i, v in enumerate(values))
        at += len(values)
        print(f"  {name:<28}{marks}")
    print(f"  time step halved: {int((ok != fine).sum())} of {ok.size} verdicts changed")
    print(f"\nFigure: {out.name}")


if __name__ == "__main__":
    bias_scan() if "--scan" in sys.argv else main()
