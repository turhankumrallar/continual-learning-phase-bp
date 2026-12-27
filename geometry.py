"""Generate the two-coordinate projection in the report from the worked example."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams["svg.hashsalt"] = "phase-geometry"
out = Path(__file__).parent / "output"
out.mkdir(exist_ok=True)
fig, axes = plt.subplots(1, 2, figsize=(8, 2.45))
for ax, radius, q, name in zip(axes, [2, 5], [(3, 4), (0, 2)], ["Phase-BP", "RO-Phase-BP"]):
    q = np.array(q, dtype=float)
    p = radius * q / np.linalg.norm(q)
    limit = max(radius, max(q)) * 1.16
    theta = np.linspace(-0.15, 1.72, 160)
    ax.plot(radius * np.cos(theta), radius * np.sin(theta), color="#274978", lw=1.7)
    ax.plot([0, q[0], p[0]], [0, q[1], p[1]], "--", color="#777777", lw=1)
    ax.axhline(0, lw=.6, color="gray")
    ax.axvline(0, lw=.6, color="gray")
    for point, label, color in [(q, "q", "#313131"), (p, "p", "#b33429")]:
        ax.scatter(*point, color=color, s=28)
        ax.annotate(f"{label} = ({point[0]:g}, {point[1]:g})", point,
                    xytext=(10, 7 if radius == 5 and label == "p" else 0), textcoords="offset points", va="center", color=color)
    ax.text(radius * .63, radius * .32, f"r = {radius}", color="#274978", ha="center")
    ax.set(xlim=(-.22 * limit, 1.35 * limit), ylim=(-.21 * limit, limit), aspect="equal")
    ax.set_title(name, fontsize=11, fontweight="normal")
    ax.axis("off")
fig.tight_layout(pad=.3)
fig.savefig(out / "geometry.svg", metadata={"Date": None})
