"""
Bias sweep & full-truth-table gate for setun_circuit.py.
Requires a cell-model adapter implementing CellModelProtocol (or swap in
the stub below for standalone smoke testing).
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Protocol
import numpy as np

TRITS: tuple[int, int, int] = (-1, 0, 1)
ALL_WRITE_PAIRS: tuple[tuple[int, int], ...] = tuple(
    (src, dst) for src in TRITS for dst in TRITS
)


class SetunCellAdapter(Protocol):
    """Adapter around your 2-core Setun circuit simulator in setun_circuit.py."""

    def write_margin(self, src: int, dst: int, bias_v: float, clock_hz: float) -> float:
        """Return signed write margin (> 0 means clean transition src -> dst)."""

    def disturb_margin(self, state: int, bias_v: float, clock_hz: float) -> float:
        """Return signed half-select/disturb margin (> 0 means no accidental flip)."""

    def hold_margin(self, state: int, bias_v: float, clock_hz: float) -> float:
        """Return signed retention margin (> 0 means state holds over clock period)."""


@dataclass
class BiasSweepResult:
    bias_v: float
    clock_hz: float
    writes_passed: int
    failed_writes: list[tuple[int, int]]
    min_write_margin: float
    min_disturb_margin: float
    min_hold_margin: float
    feasible: bool

    @property
    def worst_overall_margin(self) -> float:
        return min(self.min_write_margin, self.min_disturb_margin, self.min_hold_margin)


def sweep_bias_operating_window(
    cell: SetunCellAdapter,
    bias_values: np.ndarray,
    clock_hz: float = 100_000.0,
    min_margin_floor: float = 0.0,
) -> list[BiasSweepResult]:
    results: list[BiasSweepResult] = []

    for bias_v in bias_values:
        b = float(bias_v)
        write_margins: list[float] = []
        failed_writes: list[tuple[int, int]] = []

        for src, dst in ALL_WRITE_PAIRS:
            wm = float(cell.write_margin(src, dst, b, clock_hz))
            write_margins.append(wm)
            if wm <= min_margin_floor:
                failed_writes.append((src, dst))

        disturb_margins = [float(cell.disturb_margin(s, b, clock_hz)) for s in TRITS]
        hold_margins = [float(cell.hold_margin(s, b, clock_hz)) for s in TRITS]

        min_w = min(write_margins)
        min_d = min(disturb_margins)
        min_h = min(hold_margins)

        writes_passed = len(ALL_WRITE_PAIRS) - len(failed_writes)
        feasible = (
            writes_passed == len(ALL_WRITE_PAIRS)
            and min_d > min_margin_floor
            and min_h > min_margin_floor
        )

        results.append(
            BiasSweepResult(
                bias_v=b,
                clock_hz=float(clock_hz),
                writes_passed=writes_passed,
                failed_writes=failed_writes,
                min_write_margin=min_w,
                min_disturb_margin=min_d,
                min_hold_margin=min_h,
                feasible=feasible,
            )
        )

    return results


def select_best_baseline(results: list[BiasSweepResult]) -> BiasSweepResult | None:
    feasible = [r for r in results if r.feasible]
    if not feasible:
        return None
    # Maximize worst-case margin across write, disturb, and hold together
    return max(feasible, key=lambda r: r.worst_overall_margin)


def print_sweep_report(results: list[BiasSweepResult]) -> None:
    print(
        f"{'bias_V':>7} | {'w_pass':>6} | {'min_W':>7} | {'min_D':>7} | {'min_H':>7} | {'OK':>3} | failed_writes"
    )
    print("-" * 78)
    for r in results:
        ok = "YES" if r.feasible else "NO"
        fails = ",".join(f"{s}->{d}" for s, d in r.failed_writes) if r.failed_writes else "-"
        print(
            f"{r.bias_v:7.3f} | {r.writes_passed:2d}/9   | {r.min_write_margin:7.3f} | "
            f"{r.min_disturb_margin:7.3f} | {r.min_hold_margin:7.3f} | {ok:>3} | {fails}"
        )


def save_sweep_artifacts(results: list[BiasSweepResult], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "bias_sweep.jsonl"
    csv_path = out_dir / "bias_sweep.csv"

    with jsonl_path.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(asdict(r)) + "\n")

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "bias_v",
                "clock_hz",
                "writes_passed",
                "failed_writes",
                "min_write_margin",
                "min_disturb_margin",
                "min_hold_margin",
                "feasible",
            ],
        )
        writer.writeheader()
        for r in results:
            row = asdict(r)
            row["failed_writes"] = ";".join(f"{s}->{d}" for s, d in r.failed_writes)
            writer.writerow(row)


# ---------------------------------------------------------------------------
# Example adapter stub (replace with your real setun_circuit.py cell solver)
# ---------------------------------------------------------------------------
class PlaceholderSetunCell:
    def write_margin(self, src: int, dst: int, bias_v: float, clock_hz: float) -> float:
        # Penalize shifts away from ~1.6 V bias and penalize direct +-1 reversals
        center_err = abs(bias_v - 1.60)
        reversal_penalty = 0.25 if abs(dst - src) == 2 else 0.0
        freq_penalty = max(0.0, (clock_hz - 200_000.0) / 500_000.0)
        return 0.65 - 0.85 * center_err - reversal_penalty - freq_penalty

    def disturb_margin(self, state: int, bias_v: float, clock_hz: float) -> float:
        zero_bias_penalty = 0.35 if state == 0 else 0.0
        return 0.40 + 0.25 * (bias_v - 1.20) - zero_bias_penalty

    def hold_margin(self, state: int, bias_v: float, clock_hz: float) -> float:
        return 0.55 - 0.20 * abs(bias_v - 1.65) - (0.05 if state != 0 else 0.0)


if __name__ == "__main__":
    biases = np.linspace(1.0, 2.6, 17)
    cell = PlaceholderSetunCell()
    print("PLACEHOLDER CELL: made-up margins to test the harness. Real cell: python setun_adapter.py\n")
    sweep = sweep_bias_operating_window(cell, biases, clock_hz=100_000.0)
    print_sweep_report(sweep)

    best = select_best_baseline(sweep)
    if best is None:
        print("\nNo feasible 9/9-write + margin-positive bias point found.")
    else:
        print(
            f"\nRecommended baseline: bias={best.bias_v:.3f} V "
            f"(min_W={best.min_write_margin:.3f}, min_D={best.min_disturb_margin:.3f}, "
            f"min_H={best.min_hold_margin:.3f})"
        )
        save_sweep_artifacts(sweep, Path("runs/setun_bias_sweep"))
