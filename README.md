# Setun trit

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25617216.svg)](https://doi.org/10.5281/zenodo.25617216)

[Русская версия](README.ru.md) | [中文版](README.zh-CN.md)

A Christmas gift to humanity, 2026.

Python models of a **trit**, a three-valued digit (-1, 0, +1), made the way the Setun
computer (Moscow State University, 1958) made it: ferrite cores and diodes.

**Nothing here has been built or measured.** These are models.

## The cell

Two ferrite cores, two diodes and a shared input winding. Each core has only two
states, rest and set.

| Value | What happens |
|---|---|
| +1 | a pulse on wire 1 |
| -1 | a pulse on wire 2 |
| 0 | no pulse |

Swapping the two wires negates the value. Reading a cell empties it, so a stored trit
is passed round two cells on opposite clock phases.

The cell and its threshold logic are not new. They are the work of N. P. Brusentsov and
colleagues: [Threshold realization of ternary logic by electromagnetic means](https://www.computer-museum.ru/books/setun/brusencov_04.pdf)
(in Russian). That paper gives no core size or turn counts for the original Setun, so
the turn counts here come from the later Setun-70. The trit store and the serial adder
in `setun.py` are new constructions for this model, not Setun's documented circuits.

## Results: circuit model

Pair of cells, 200 kHz clock, bias plus diode drop 2.2 V (`setun_baseline.txt`).

| Test | Result |
|---|---|
| Hold +1, 0 and -1 | all three |
| Write any value over any value, from ideal outside sources | 9/9 |
| Core left part-set | under half falls to 0; half or more restores fully |
| Energy drawn from the pulse supply per clock | +-1: 0.71 uJ; 0: 0.005 uJ |

The logic model (`setun.py`) adds correctly on all 27 input combinations, and got
2000 of 2000 18-trit serial additions right with pulses off by up to 5%.

![Cell pair passing a +1 back and forth](setun_cell.png)

## Results: bias sweep

`setun_adapter.py` runs the harness in `bias_sweep.py` on the circuit model, from
1.0 to 2.6 V in 0.1 V steps.

| Clock | Voltages with 9/9 writes and positive margins | Bias with the largest worst-case margin |
|---|---|---|
| 100 kHz | 1.0 to 2.1 V | 1.1 V (margin 0.27) |
| 200 kHz | 1.7 to 2.6 V | 1.9 V (margin 0.14) |

The baseline stays at 2.2 V, where stray signals are rejected equally in both
directions. The harness's rule, the largest worst-case margin, picks a different
point. Which is better depends on what you need. Full tables are in `bias_sweep_report.txt`;
at half the time step the two best points give the same margins.

A write or hold margin is the largest fractional error in any one of supply, bias,
coercivity, turns or write pulse that still works.

## Limits

- The circuit solver is a simple time-step model written for this project, not SPICE.
- Core properties are assumed, typical of a small square-loop ferrite: coercive force
  0.25 ampere-turns, switching constant 0.33 ampere-turn microseconds, flux swing
  0.12 uWb. A real core will differ. Measure one before trusting any voltage above.
- `PlaceholderSetunCell` in `bias_sweep.py` returns made-up numbers. It only tests the
  harness.
- `trit.py` is a separate, abstract trit (a particle in three wells), not Setun.
- In `testbench.png` the qutrit curve is a state fidelity and cannot be compared with
  the adder accuracy curves. In the drift channel the 0 state errs at a quarter of the
  stated rate.

## Run

Needs Python with NumPy and Matplotlib (tested on Python 3.13).

```
pip install -r requirements.txt
python setun.py              # logic model and adder
python setun_circuit.py      # circuit model and baseline, about 5 minutes
python setun_circuit.py --scan
python setun_adapter.py      # bias sweep, uses 6 processes, allow 30 minutes
python trit.py               # three-well trit
python bridge.py             # noise testbench
```

## How it was made

Code and text were written with Claude (Anthropic) at the author's direction.
`ternary_testbench.py` and `bias_sweep.py` were supplied by the author; the only change
is a warning line in `bias_sweep.py`.

## Licence

MIT. Use it, change it, build it.

Mark David Louise Kruger, Edmonton
