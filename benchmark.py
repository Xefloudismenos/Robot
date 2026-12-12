import csv
import statistics
import time
from typing import Dict, List, Tuple

from world import SimulationWorld

SEEDS = [10, 20, 30, 40, 50]


def run_trial(scenario: str, ctrl_mode: str, unc_mode: str, seed: int, steps: int) -> Dict[str, float]:
    world = SimulationWorld(scenario=scenario, seed=seed)
    t0 = time.perf_counter()
    for _ in range(steps):
        world.step(ctrl_mode=ctrl_mode, unc_mode=unc_mode, noisy=True, compute_bvc=False)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    stats = world.get_stats()
    stats["ms_per_step"] = elapsed_ms / steps
    stats["seed"] = seed
    return stats


def fmt_mean_std(vals: List[float], decimals: int = 1) -> str:
    m = statistics.mean(vals)
    s = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return f"{m:.{decimals}f} ± {s:.{decimals}f}"


def run_suite(
    title: str,
    scenario: str,
    configs: List[Tuple[str, str]],
    steps: int,
    rows: List[List],
) -> None:
    print(f"\n### {title} ({len(SEEDS)} seeds x {steps} steps)\n")
    print("| Controller | Uncertainty | Goals Reached | Collisions | Map Cov (%) | Mean EKF Err (px) | Energy | Step (ms) |")
    print("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")

    for ctrl, unc in configs:
        results = [run_trial(scenario, ctrl, unc, s, steps) for s in SEEDS]
        for r in results:
            rows.append([
                scenario, ctrl, unc, r["seed"],
                int(r["goals_done"]), int(r["collisions"]),
                round(r["mapped_pct"], 2), round(r["avg_ekf_err"], 2),
                round(r["total_energy"], 1), round(r["ms_per_step"], 3),
            ])
        print(
            f"| {ctrl} | {unc} "
            f"| {fmt_mean_std([r['goals_done'] for r in results], 1)} "
            f"| {fmt_mean_std([r['collisions'] for r in results], 1)} "
            f"| {fmt_mean_std([r['mapped_pct'] for r in results], 1)} "
            f"| {fmt_mean_std([r['avg_ekf_err'] for r in results], 2)} "
            f"| {fmt_mean_std([r['total_energy'] for r in results], 1)} "
            f"| {fmt_mean_std([r['ms_per_step'] for r in results], 2)} |"
        )


def main() -> None:
    rows: List[List] = []

    run_suite(
        title="Experiment 1: Swarm Arena (Controller Comparison)",
        scenario="swarm",
        configs=[
            ("CBF-HPI", "directional"),
            ("U-BVC", "directional"),
            ("APF", "directional"),
        ],
        steps=1200,
        rows=rows,
    )

    run_suite(
        title="Experiment 2: Narrow Corridor Ablation (Directional vs Isotropic EKF Uncertainty)",
        scenario="corridor",
        configs=[
            ("CBF-HPI", "directional"),
            ("CBF-HPI", "isotropic"),
            ("U-BVC", "directional"),
            ("U-BVC", "isotropic"),
        ],
        steps=900,
        rows=rows,
    )

    with open("benchmark_results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "scenario", "controller", "uncertainty", "seed", "goals_done",
            "collisions", "mapped_pct", "mean_ekf_err_px", "total_energy", "ms_per_step",
        ])
        writer.writerows(rows)
    print("\nSaved per-seed metrics to benchmark_results.csv")


if __name__ == "__main__":
    main()