import csv
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
CAP_CSV = ROOT / "cap.csv"
LINE_CSV = ROOT / "line.csv"
OUT_PNG = ROOT / "current_steps.png"


def load_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def main():
    cap_rows = load_csv(CAP_CSV)
    line_rows = load_csv(LINE_CSV)

    cap_x = [int(r["N"]) / 1024.0 for r in cap_rows]
    cap_y = [float(r["avg_lat"]) for r in cap_rows]
    cap_long = [int(r["long_cnt"]) for r in cap_rows]

    line_x = [int(r["dN"]) for r in line_rows]
    line_y = [float(r["avg_lat"]) for r in line_rows]
    line_long = [int(r["long_cnt"]) for r in line_rows]

    overflow_idx = next((i for i, v in enumerate(cap_long) if v > 0), None)
    overflow_x = cap_x[overflow_idx] if overflow_idx is not None else None
    overflow_y = cap_y[overflow_idx] if overflow_idx is not None else None

    base_window = line_long[: min(32, len(line_long))]
    base_long = min(base_window) if base_window else 0
    jump_idx = next((i for i, v in enumerate(line_long) if line_x[i] >= 128 and v > base_long * 2), None)
    jump_x = line_x[jump_idx] if jump_idx is not None else None
    jump_y = line_y[jump_idx] if jump_idx is not None else None

    plt.rcParams.update(
        {
            "font.size": 12,
            "axes.labelsize": 14,
            "axes.titlesize": 15,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
        }
    )

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.2, 8.0), constrained_layout=True)

    ax1.plot(cap_x, cap_y, color="#1f4ed8", linewidth=1.6, alpha=0.9)
    ax1.scatter(cap_x, cap_y, s=20, color="#1d4ed8", zorder=3)
    ax1.set_title("Capacity Scan")
    ax1.set_xlabel("Array Size (KB)")
    ax1.set_ylabel("Latency (cycles)")
    ax1.grid(True, alpha=0.25)

    if overflow_x is not None:
        ax1.axvline(overflow_x, color="#111827", linestyle="--", linewidth=1.2, alpha=0.8)
        ax1.annotate(
            f"first overflow\n{overflow_x:.2f} KB",
            xy=(overflow_x, overflow_y),
            xytext=(overflow_x + 0.18, overflow_y + 0.9),
            arrowprops={"arrowstyle": "->", "lw": 1.1, "color": "#111827"},
            color="#111827",
        )

    ax1b = ax1.twinx()
    ax1b.plot(cap_x, cap_long, color="#9a3412", linewidth=1.1, alpha=0.55)
    ax1b.set_ylabel("Long Count", color="#9a3412")
    ax1b.tick_params(axis="y", colors="#9a3412")

    ax2.plot(line_x, line_y, color="#1f4ed8", linewidth=1.6, alpha=0.9)
    ax2.scatter(line_x, line_y, s=26, color="#1d4ed8", zorder=3)
    ax2.set_title("Post-overflow Step Pattern")
    ax2.set_xlabel("Extra Bytes from First Overflow")
    ax2.set_ylabel("Latency (cycles)")
    ax2.grid(True, alpha=0.25)

    ax2b = ax2.twinx()
    ax2b.plot(line_x, line_long, color="#9a3412", linewidth=1.1, alpha=0.6)
    ax2b.set_ylabel("Long Count", color="#9a3412")
    ax2b.tick_params(axis="y", colors="#9a3412")

    if jump_x is not None:
        ax2.axvline(jump_x, color="#111827", linestyle="--", linewidth=1.2, alpha=0.8)
        ax2.annotate(
            f"visible jump\n~{jump_x} B",
            xy=(jump_x, jump_y),
            xytext=(jump_x + 110, jump_y + 1.0),
            arrowprops={"arrowstyle": "->", "lw": 1.1, "color": "#111827"},
            color="#111827",
        )

    fig.suptitle("Fine-grained P-chasing from Current Data", fontsize=16)
    fig.savefig(OUT_PNG, dpi=180)
    print(f"wrote {OUT_PNG}")


if __name__ == "__main__":
    main()
