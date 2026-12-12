import csv
import os
import statistics
from collections import defaultdict
import matplotlib.pyplot as plt


def _safe_std(vals):
    return statistics.stdev(vals) if len(vals) > 1 else 0.0


def main() -> None:
    if not os.path.exists("benchmark_results.csv"):
        raise FileNotFoundError("Run benchmark.py first to generate benchmark_results.csv")

    grouped = defaultdict(list)
    with open("benchmark_results.csv", "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            key = (row["scenario"], row["controller"], row["uncertainty"])
            grouped[key].append({
                "goals": float(row["goals_done"]),
                "collisions": float(row["collisions"]),
                "mapped": float(row["mapped_pct"]),
            })

    os.makedirs("assets", exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), dpi=150)
    fig.patch.set_facecolor("#181a1f")

    # Panel 1: Swarm Arena Controller Comparison
    ax = axes[0]
    ax.set_facecolor("#21252b")
    ctrls = ["CBF-HPI", "U-BVC", "APF"]
    goals_m = [statistics.mean(r["goals"] for r in grouped[("swarm", c, "directional")]) for c in ctrls]
    goals_s = [_safe_std([r["goals"] for r in grouped[("swarm", c, "directional")]]) for c in ctrls]
    col_m = [statistics.mean(r["collisions"] for r in grouped[("swarm", c, "directional")]) for c in ctrls]
    col_s = [_safe_std([r["collisions"] for r in grouped[("swarm", c, "directional")]]) for c in ctrls]

    x = range(len(ctrls))
    ax.bar([i - 0.18 for i in x], goals_m, yerr=goals_s, width=0.35, label="Goals Reached", color="#38bdf8", capsize=4)
    ax.bar([i + 0.18 for i in x], col_m, yerr=col_s, width=0.35, label="Collisions", color="#f87171", capsize=4)
    ax.set_xticks(list(x))
    ax.set_xticklabels(ctrls, color="white")
    ax.tick_params(colors="white")
    ax.set_title("Swarm Arena: Controller Comparison", color="white", fontsize=10, fontweight="bold")
    ax.legend(facecolor="#181a1f", labelcolor="white", fontsize=8)
    ax.grid(axis="y", alpha=0.2, color="gray")

    # Panel 2: Narrow Corridor Uncertainty Ablation
    ax2 = axes[1]
    ax2.set_facecolor("#21252b")
    labels = ["CBF-HPI\n(Directional)", "CBF-HPI\n(Isotropic)", "U-BVC\n(Directional)", "U-BVC\n(Isotropic)"]
    keys = [
        ("corridor", "CBF-HPI", "directional"),
        ("corridor", "CBF-HPI", "isotropic"),
        ("corridor", "U-BVC", "directional"),
        ("corridor", "U-BVC", "isotropic"),
    ]
    g2_m = [statistics.mean(r["goals"] for r in grouped[k]) for k in keys]
    g2_s = [_safe_std([r["goals"] for r in grouped[k]]) for k in keys]
    c2_m = [statistics.mean(r["collisions"] for r in grouped[k]) for k in keys]
    c2_s = [_safe_std([r["collisions"] for r in grouped[k]]) for k in keys]

    x2 = range(len(labels))
    ax2.bar([i - 0.18 for i in x2], g2_m, yerr=g2_s, width=0.35, label="Goals Reached", color="#34d399", capsize=4)
    ax2.bar([i + 0.18 for i in x2], c2_m, yerr=c2_s, width=0.35, label="Collisions", color="#fb923c", capsize=4)
    ax2.set_xticks(list(x2))
    ax2.set_xticklabels(labels, color="white", fontsize=8)
    ax2.tick_params(colors="white")
    ax2.set_title("Narrow Corridor: Directional vs Isotropic EKF", color="white", fontsize=10, fontweight="bold")
    ax2.legend(facecolor="#181a1f", labelcolor="white", fontsize=8)
    ax2.grid(axis="y", alpha=0.2, color="gray")

    plt.tight_layout()
    out_path = os.path.join("assets", "benchmark_results.png")
    plt.savefig(out_path, facecolor=fig.get_facecolor())
    print(f"Saved plot to {out_path}")


if __name__ == "__main__":
    main()