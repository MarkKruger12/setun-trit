"""setun_cell.png with Russian labels. Run:  python figure_ru.py"""
from pathlib import Path

import matplotlib.pyplot as plt

import setun_circuit as sc

p, trit = sc.batch([{}])
out = Path(__file__).with_name("setun_cell_ru.png")
sc.figure(sc.simulate(p, trit, record=True)["trace"], out)

fig = plt.gcf()
top, middle, bottom = fig.axes
for axis in fig.axes:
    for line, name in zip(axis.lines, ("ячейка A", "ячейка B")):
        line.set_label(name)
top.legend(loc="upper right", frameon=False, ncols=2)
top.set_title("Пара ячеек «Сетуни» переносит +1 (модель; свойства сердечника приняты)")
top.set_ylabel("питание, ампер-витки")
middle.set_ylabel("ток в проводе 1, мА")
bottom.set_ylabel("сердечник P (-1 покой, +1 уст.)")
bottom.set_xlabel("время, мкс (тактовая частота 200 кГц)")
fig.savefig(out, dpi=130)
print(out.name)
