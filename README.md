# Multi-Robot Swarm Navigation & Computational Geometry Simulator

A lightweight, pure-Python/NumPy multi-robot simulation framework combining exact 2D computational geometry, anisotropic EKF state estimation, decentralized auction-based task allocation, and real-time safety filtering for differential-drive robot teams.

## Key Features

- **Exact 2D CBF-QP via Half-Plane Intersection (CBF-HPI):** Feedback-linearizes differential-drive kinematics around a lookahead point and clips the rotated feasible velocity box against linearized Control Barrier Function half-planes in clearance-priority order.
- **Uncertainty-Buffered Voronoi Cells (U-BVC):** Partitions free space online via separating peer bisectors and local obstacle tangent half-planes padded by EKF position uncertainty.
- **Directional vs. Isotropic Covariance Projection:** Evaluates safety margins along each constraint normal $\mathbf{n}$ using $\sigma_{\mathbf{n}} = \sqrt{\mathbf{n}^\top \Sigma_{xy} \mathbf{n}}$ rather than the conservative isotropic bound $\sqrt{\operatorname{tr}(\Sigma_{xy})}$, preserving traversability in narrow corridors with longitudinal wheel-slip drift.
- **Exact Minkowski Configuration Space:** Computes the $O(n + m)$ Minkowski sum of convex polygonal obstacles with a regular polygonal approximation of the robot footprint for exact C-space obstacle inflation and visualization.
- **Range-Bearing EKF & Decentralized Mesh Mapping:** Joseph-form EKF covariance updates from landmark beacons, 360° LiDAR log-odds occupancy grid mapping, packet-loss peer-to-peer map merging, and greedy auction goal assignment.
- **ROS 2 Telemetry Bridge (`udp_to_ros2.py`):** Streams JSON poses, $2 \times 2$ covariance matrices, and U-BVC polygons over localhost UDP (`127.0.0.1:5005`) to standard `nav_msgs/Odometry` and `visualization_msgs/MarkerArray` topics for RViz2.

## Repository Structure

```text
├── config.py             # Arena geometry, robot limits, sensor & comms constants
├── models.py             # Core data structures (Obstacle, PolygonObstacle, Landmark, GoalNode)
├── geometry.py           # O(n+m) Minkowski sum, half-plane clipping, projection & U-BVC
├── planners.py           # 8-connected A* with LOS pruning, CBF-HPI, U-BVC & APF controllers
├── robot.py              # Differential-drive kinematics, 360° LiDAR, EKF & frontier exploration
├── world.py              # Headless multi-robot engine, mesh comms, auctions & C-space resolution
├── main.py               # Interactive Tkinter GUI with live layer toggles & CSV export
├── benchmark.py          # Multi-seed headless benchmark suite (Swarm & Narrow Corridor ablation)
├── plot_benchmarks.py    # Generates summary figures from benchmark_results.csv
├── benchmark_results.csv # Per-seed quantitative metrics from the benchmark suite
├── udp_to_ros2.py        # ROS 2 (Galactic/Humble/Jazzy) UDP-to-RViz2 telemetry bridge
├── tests/                # Pytest unit and integration test suite
│   └── test_geometry.py
└── assets/               # Benchmark plots and GUI visual captures
    └── benchmark_results.png
```

## Installation

Python 3.9+ is recommended.

```bash
git clone [https://github.com/Xefloudismenos/Robot.git](https://github.com/Xefloudismenos/Robot.git)
cd Robot
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

> **Linux (Ubuntu/Debian) note:** If Tkinter is not pre-installed, install it with:
> ```bash
> sudo apt install python3-tk
> ```

## Usage

### 1. Interactive GUI Simulator

Launch the interactive Tkinter interface to toggle controllers (`CBF-HPI`, `U-BVC`, `APF`), uncertainty models (`Directional` vs. `Isotropic`), scenarios (`Swarm Arena`, `Narrow Corridor`), and visualization layers in real time:

```bash
python main.py
```

- **Left-click** on the arena to add or remove a static obstacle.
- **Right-click** on the arena to spawn a new goal.

### 2. Headless Benchmarks & Plots

Run the multi-seed evaluation suite (5 seeds) and generate `benchmark_results.csv` along with `assets/benchmark_results.png`:

```bash
python benchmark.py
python plot_benchmarks.py
```

### 3. Unit & Integration Tests

Verify computational geometry primitives, kinematic CBF-HPI bounds, A* corner-cutting prevention, and headless simulation runs:

```bash
pytest -v
```

### 4. ROS 2 / RViz2 Telemetry Bridge (Optional)

Requires a sourced ROS 2 environment (Galactic, Humble, or Jazzy) with `rclpy`, `nav_msgs`, `geometry_msgs`, and `visualization_msgs`:

```bash
python udp_to_ros2.py
```

Then enable the **UDP :5005 (ROS2)** checkbox in `main.py` and visualize `/robot_<id>/odom`, `/swarm/bvc_markers`, and `/swarm/obstacles` in RViz2 under the `map` fixed frame.

## Benchmark Results

![Benchmark Results](assets/benchmark_results.png)

### Experiment 1: Swarm Arena (Controller Comparison — 5 seeds × 1200 steps)

| Controller | Uncertainty | Goals Reached | Collisions | Map Cov (%) | Mean EKF Err (px) | Energy | Step (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **CBF-HPI** | directional | 46.6 ± 2.9 | **5.0 ± 5.7** | 99.6 ± 0.1 | 1.83 ± 0.14 | 2530.1 ± 118.4 | 23.67 ± 5.83 |
| **U-BVC** | directional | 44.0 ± 4.8 | 13.0 ± 16.1 | 99.6 ± 0.2 | 1.90 ± 0.25 | 2705.1 ± 50.5 | 17.28 ± 1.36 |
| **APF** | directional | 52.8 ± 4.2 | 47.0 ± 27.8 | 99.6 ± 0.3 | 2.19 ± 0.29 | 2470.4 ± 133.5 | 17.36 ± 3.83 |

### Experiment 2: Narrow Corridor Ablation (Directional vs. Isotropic EKF Uncertainty — 5 seeds × 900 steps)

| Controller | Uncertainty | Goals Reached | Collisions | Map Cov (%) | Mean EKF Err (px) | Energy | Step (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **CBF-HPI** | directional | 45.6 ± 16.1 | 0.2 ± 0.4 | 74.3 ± 0.5 | 2.36 ± 0.83 | 1607.3 ± 265.3 | 13.35 ± 0.66 |
| **CBF-HPI** | isotropic | 46.2 ± 11.7 | 0.2 ± 0.4 | 74.2 ± 0.8 | 2.20 ± 0.70 | 1628.7 ± 145.3 | 14.33 ± 2.17 |
| **U-BVC** | directional | 42.6 ± 14.8 | **0.0 ± 0.0** | 74.3 ± 1.1 | 2.72 ± 0.93 | 1859.6 ± 273.0 | 16.73 ± 2.59 |
| **U-BVC** | isotropic | 41.4 ± 15.7 | **0.0 ± 0.0** | 73.8 ± 0.9 | 2.65 ± 1.56 | 1928.8 ± 156.8 | 13.48 ± 0.80 |

**Key Takeaways:**
- In the cluttered **Swarm Arena** with dynamic obstacles, **CBF-HPI** reduces collisions by **89.4%** compared to APF (5.0 vs. 47.0) and by **61.5%** compared to U-BVC (5.0 vs. 13.0), while maintaining ~99.6% map coverage and low EKF localization error.
- In the **Narrow Corridor** (86 px passage), both **CBF-HPI** and **U-BVC** achieve near-zero/zero collisions (0.2 and 0.0, respectively) across all seeds, with directional and isotropic projections yielding comparable throughput at this corridor width and noise scale.

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.