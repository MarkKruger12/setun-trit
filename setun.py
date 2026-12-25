"""The Setun ternary cell, modelled at the level of current pulses.

Source: N.P. Brusentsov, "Threshold realization of ternary logic by
electromagnetic means" (computer-museum.ru/books/setun/brusencov_04.pdf).

FROM THE PAPER
  element   ferrite core with a square loop, plus a diode in its load winding;
            the ampere-turns of the inputs add on the core
  trit cell two elements sharing control windings, two signal wires:
            pulse on wire 1 = +1, on wire 2 = -1, none = 0 (NOT = swap wires)
  bias      an extra supply winding; weights above 1 = windings in series
  core      stays put if net drive <= k1*F, fully switches if >= k2*F,
            with k1 = 0.4-0.6, k2 = 1.5-2, F = magnetising ampere-turns
MINE (the paper does not give these circuits)
  the 2-cell trit store and the 5-cell serial adder below

This is a logic and tolerance model, not a magnetic or circuit simulation.
Run:  python setun.py
"""
from itertools import product

import numpy as np

K1, K2 = 0.5, 1.5
TRITS = (-1, 0, 1)


class Fault(Exception):
    """A core was driven into the zone where it half-switches."""


def limits(k1=K1, k2=K2):
    f = 1 / (k1 + k2)              # F in input-pulse units, for the widest margin
    return k1 * f, k2 * f          # stays at or below lo, switches at or above hi


def element(net):
    lo, hi = limits()
    if net >= hi - 1e-12:
        return 1
    if net <= lo + 1e-12:
        return 0
    raise Fault


class Bench:
    """Cells driven by pulses whose amplitude is off by up to +-eps."""

    def __init__(self, eps=0.0, seed=0):
        self.eps, self.rng = eps, np.random.default_rng(seed)

    def pulse(self, x):
        return x * (1 + self.rng.uniform(-self.eps, self.eps)) if x else 0.0

    def cell(self, inputs, bias=0, strobe=0):
        """inputs = [(weight, trit)]; strobe drives both elements negative."""
        total = sum(w * self.pulse(x) for w, x in inputs)
        stop = self.pulse(strobe)
        return element(bias + total - stop) - element(bias - total - stop)

    def adder(self, a, b, c):
        """a + b + c = 3*carry + s"""
        abc = [(1, a), (1, b), (1, c)]
        t1 = self.cell(abc)                # sum reaches +-1
        t2 = self.cell(abc, bias=-1)       # sum reaches +-2: the carry
        t3 = self.cell(abc, bias=-2)       # sum reaches +-3
        s = self.cell([(1, t1), (-2, t2), (1, t3)])
        return s, t2


class TritStore:
    """Two cells on opposite clock phases passing one trit round and round."""

    def __init__(self, bench):
        self.bench, self.q = bench, 0

    def clock(self, write=0, data=0):
        mid = self.bench.cell([(1, self.q)], strobe=2 * write)   # phase A
        self.q = self.bench.cell([(1, mid), (1, data)])          # phase B
        return self.q


def add_words(bench, a, b):
    """Serial adder, lowest trit first; the carry waits in one more cell."""
    out, carry = [], 0
    for x, y in zip(a, b):
        s, c = bench.adder(x, y, carry)
        out.append(s)
        carry = bench.cell([(1, c)])
    return out + [carry]


def to_trits(n, width):
    digits = []
    for _ in range(width):
        r = (n + 1) % 3 - 1
        digits.append(r)
        n = (n - r) // 3
    assert n == 0
    return digits


def value(trits):
    return sum(t * 3**i for i, t in enumerate(trits))


def worst_case(k1=K1, k2=K2):
    """Largest pulse error at which the adder is right for every input and sign."""
    lo, hi = limits(k1, k2)
    best = {}

    def note(name, inputs, bias):
        u = sum(w * x for w, x in inputs)
        active = sum(abs(w * x) for w, x in inputs)
        if active:
            for net in (bias + u, bias - u):
                margin = net - hi if net >= 1 else lo - net
                best[name] = min(best.get(name, 1.0), margin / active)

    ideal = Bench()
    for a, b, c in product(TRITS, repeat=3):
        abc = [(1, a), (1, b), (1, c)]
        for name, bias in (("t1", 0), ("t2", -1), ("t3", -2)):
            note(name, abc, bias)
        t = [ideal.cell(abc, bias=k) for k in (0, -1, -2)]
        note("sum", [(1, t[0]), (-2, t[1]), (1, t[2])], 0)
    return best


def main():
    import ternary_testbench as tb

    ideal = Bench()
    ok = sum(ideal.adder(*abc) == tb.t_sum_mod3_balanced(*abc)
             for abc in product(TRITS, repeat=3))
    print(f"Adder against your t_sum_mod3_balanced: {ok}/27")

    rng = np.random.default_rng(1)
    bench = Bench(eps=0.05, seed=2)
    top = (3**18 - 1) // 2
    good = 0
    for _ in range(2000):
        m, n = (int(v) for v in rng.integers(-top, top + 1, 2))
        good += value(add_words(bench, to_trits(m, 18), to_trits(n, 18))) == m + n
    print(f"18-trit serial additions, pulses +-5%: {good}/2000")

    store, good = TritStore(bench), 0
    for old, new in product(TRITS, repeat=2):
        store.clock(write=1, data=old)
        store.clock(write=1, data=new)
        good += all(store.clock() == new for _ in range(1000))
    print(f"Trit store, write then hold 1000 clocks, +-5%: {good}/9")

    print("\nLargest pulse error guaranteed to work, per adder cell")
    for k2 in (1.5, 2.0):
        w = worst_case(k2=k2)
        print(f"  k2={k2}: " + "  ".join(f"{n} {v:.2%}" for n, v in w.items()))

    print("\nRandom errors (k2=1.5): share of additions with a wrong or half-switched core")
    for eps in (0.05, 0.08, 0.10, 0.15):
        bench, bad, trials = Bench(eps, seed=3), 0, 20_000
        for i in range(trials):
            a, b, c = (int(v) for v in rng.integers(-1, 2, 3))
            try:
                bad += bench.adder(a, b, c) != tb.t_sum_mod3_balanced(a, b, c)
            except Fault:
                bad += 1
        print(f"  +-{eps:.0%}: {bad / trials:.3%}")


if __name__ == "__main__":
    main()
