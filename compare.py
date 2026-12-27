"""Summarize paired online and frozen results. Run from the repository root."""

from pathlib import Path
import csv
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams["svg.hashsalt"] = "recall"

import sys
base = Path(__file__).parent
data = Path(sys.argv[1]) if len(sys.argv)>1 else base / "data"
out = (data if len(sys.argv)>1 else base) / "output"
out.mkdir(exist_ok=True)
seeds = [42, 43, 44]
methods = ["BP", "CBP", "FFT-BP", "FFT-CBP", "Phase-BP", "Amplitude-BP"]
controls = ["Norm-BP", "RO-Phase-BP"]


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save(name, header, rows):
    with (out / name).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def summary(values):
    return [round(float(x), 4) for x in (values.mean(), values.std(ddof=1))]


def online():
    acc = {}
    windows = {}
    time = {"cpu": 0, "gpu": 0}
    for m in methods:
        streams = []
        for s in seeds:
            rows = read(data / str(s) / (m + ".csv"))
            assert len(rows) == 6000
            for i, r in enumerate(rows):
                assert int(r["task"]) == i // 60 + 1
                assert int(r["examples"]) == (i % 60 + 1) * 1000
            time["gpu" if m == "BP" and s != 42 else "cpu"] += float(rows[-1]["seconds"]) / 3600
            streams.append([int(r["correct"]) for r in rows])
        counts = np.array(streams).reshape(3, 100, 60)
        acc[m] = counts[:, :, -1] / 600
        windows[m] = np.diff(counts[:, :, [0, 9, 59]], axis=2, prepend=0)
    print("Six-method process hours", time)
    for m in controls:
        records = [r for r in read(data / "recall/training.csv") if r["method"] == m]
        assert [int(r["task"]) for r in records] == list(range(1, 101))
        assert max(float(r["max_error"]) for r in records) < 2e-6
        acc[m] = np.array([[int(r[f"correct{s}"]) for r in records] for s in seeds]) / 600
        print(m, "joint GPU minutes", sum(float(r["seconds"]) for r in records) / 60)
    result = []
    for m, a in acc.items():
        early, late = a[:, :10].mean(1), a[:, -10:].mean(1)
        result.append([m, *summary(early), *summary(late), *summary(late - early)])
        print(m, result[-1][1:], "late vs CBP", (late - acc["CBP"][:, -10:].mean(1)).round(4))
    save(
        "online.csv",
        ["method", "first", "sd_first", "last", "sd_last", "change", "sd_change"],
        result,
    )
    # Pool the ten late tasks across all three seeds.
    extra = (windows["Phase-BP"][:, 90:] - windows["CBP"][:, 90:]).sum((0, 1))
    lead = 100 * extra / (30 * np.array([1000, 9000, 50000]))
    fig, axes = plt.subplots(1, 2, figsize=(9, 1.82))
    for ax, values, title in zip(axes, [lead, extra], ["Accuracy lead (points)", "Extra correct predictions"]):
        ax.barh(range(3), values, color="#b33429", height=.52)
        ax.set_yticks(range(3), ["First 1,000", "Next 9,000", "Last 50,000"])
        ax.invert_yaxis()
        ax.set_xlim(0, max(values) * 1.35)
        ax.set_xticks([])
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
        ax.set_title(title, loc="left", fontsize=11)
        for i, v in enumerate(values):
            ax.text(v + .035 * max(values), i, f"{v:,.0f}" if values is extra else f"{v:.2f}", va="center")
    fig.tight_layout(pad=.45)
    fig.savefig(out / "gains.svg", metadata={"Date": None})
    for start in [0, 90]:
        for m, a in windows.items():
            n = a[:, start : start + 10].sum(1)
            print(start + 1, m, n.sum(0), (n.mean(0) / [100, 900, 5000]).round(4))


def retention():
    frozen = read(data / "recall/frozen.csv")
    relearn = read(data / "recall/relearn.csv")
    rows = []
    curves = {}
    for m in methods + controls:
        curves[m] = []
        for s in seeds:

            def subset(r):
                return r["method"] == m and int(r["seed"]) == s

            values = [r for r in frozen if subset(r)]
            assert [int(r["task"]) for r in values] == list(range(1, 102))
            f = np.array([float(r["accuracy"]) for r in values])
            curves[m].append(f)
            u = {
                (int(r["task"]), int(r["steps"])): float(r["accuracy"])
                for r in relearn
                if subset(r)
            }
            assert len(u) == 10
            for task in (1, 101):
                assert abs(u[task, 0] - f[task - 1]) < 0.05
            rows.append(
                [
                    m,
                    s,
                    *f[[99, 98, 96, 94, 0]],
                    round(f[94:99].mean(), 4),
                    *[u[t, n] for t in (1, 101) for n in (100, 500, 1000, 3000)],
                ]
            )
        a = np.array(curves[m])
        print(m, "recent", a[:, 94:99].mean(1), summary(a[:, 94:99].mean(1)))
    save(
        "retention.csv",
        ["method", "seed", "t100", "t99", "t97", "t95", "t1", "recent"]
        + [f"t{t}_{n}" for t in (1, 101) for n in (100, 500, 1000, 3000)],
        rows,
    )
    fig, ax = plt.subplots(figsize=(8.5, 3.55))
    for m, color, marker in zip(
        ["Phase-BP", "RO-Phase-BP", "Norm-BP", "CBP"],
        ["#b33429", "#184780", "#825597", "#087965"],
        "os^D",
    ):
        y = np.array(curves[m])[:, 99:88:-1]
        ax.plot(range(11), y.mean(0), color=color, marker=marker, ms=4, label=m)
    ax.axvspan(.5, 5.5, color="#edf3f6", zorder=0)
    ax.axhline(10, color="gray", ls=":", lw=1)
    ax.set(
        xticks=range(11),
        yticks=[0, 10, 30, 50, 70, 90, 100],
        ylim=(0, 102),
        ylabel="Test accuracy (%)",
        xlabel="Tasks since training on this permutation",
    )
    ax.grid(axis="y", alpha=0.25)
    ax.spines[:].set_visible(False)
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout(pad=0.4)
    fig.savefig(out / "retention.svg", metadata={"Date": None})


if __name__ == "__main__":
    online()
    retention()
