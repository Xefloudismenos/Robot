import math
import os
import sys
import numpy as np

_HERE = os.path.abspath(os.path.dirname(__file__))
for _p in (_HERE, os.path.abspath(os.path.join(_HERE, ".."))):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from config import LOOKAHEAD_L, V_MAX, W_MAX
from geometry import (
    clip_polygon_halfplane,
    directional_std,
    isotropic_std,
    minkowski_sum_convex,
    point_in_convex_polygon,
    polygon_area,
    project_point_to_polygon,
)
from models import PolygonObstacle
from planners import compute_astar_path, compute_cbf_hpi_velocity
from world import SimulationWorld


def test_minkowski_sum_squares():
    sq_a = [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)]
    sq_b = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
    c_obs = minkowski_sum_convex(sq_a, sq_b)
    assert len(c_obs) == 4
    assert math.isclose(polygon_area(c_obs), 16.0, rel_tol=1e-6)
    assert point_in_convex_polygon((2.5, 2.5), c_obs)


def test_halfplane_clip_and_projection():
    box = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
    clipped = clip_polygon_halfplane(box, 1.0, 0.0, 4.0)
    assert math.isclose(polygon_area(clipped), 60.0, rel_tol=1e-6)

    proj = project_point_to_polygon((1.0, 5.0), clipped)
    assert math.isclose(proj[0], 4.0, abs_tol=1e-6)
    assert math.isclose(proj[1], 5.0, abs_tol=1e-6)


def test_directional_vs_isotropic_covariance():
    # Elongated uncertainty along x-axis (sigma_x = 10, sigma_y = 2)
    P_xy = np.diag([100.0, 4.0])
    sig_x = directional_std(P_xy, 1.0, 0.0)
    sig_y = directional_std(P_xy, 0.0, 1.0)
    sig_iso = isotropic_std(P_xy)

    assert math.isclose(sig_x, 10.0, rel_tol=1e-6)
    assert math.isclose(sig_y, 2.0, rel_tol=1e-6)
    assert sig_y < sig_x < sig_iso


def test_cbf_hpi_blocks_collision_course():
    l_pos = np.array([100.0, 100.0])
    v_nom = np.array([100.0, 0.0])  # Driving straight toward obstacle at x=122
    obs_hit = [np.array([122.0, 100.0])]
    P_xy = np.diag([4.0, 4.0])

    v_cmd, _, triggered = compute_cbf_hpi_velocity(
        l_pos=l_pos,
        v_nom=v_nom,
        theta=0.0,
        P_xy=P_xy,
        close_hits_est=obs_hit,
        obstacles=[],
        polygons=[],
        peers={},
        my_vel=np.array([50.0, 0.0]),
        unc_mode="directional",
    )
    assert triggered is True
    assert v_cmd[0] < v_nom[0]
    # Returned lookahead velocity respects diff-drive kinematic limits
    assert -0.35 * V_MAX - 1e-6 <= v_cmd[0] <= V_MAX + 1e-6
    assert abs(v_cmd[1]) <= LOOKAHEAD_L * W_MAX + 1e-6


def test_cbf_hpi_pushes_out_when_inside_polygon():
    poly = PolygonObstacle([(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)])
    # Robot estimate accidentally inside right edge of polygon
    l_pos = np.array([96.0, 50.0])
    v_nom = np.array([-40.0, 0.0])
    P_xy = np.diag([4.0, 4.0])

    v_cmd, min_clear, triggered = compute_cbf_hpi_velocity(
        l_pos=l_pos,
        v_nom=v_nom,
        theta=0.0,
        P_xy=P_xy,
        close_hits_est=[],
        obstacles=[],
        polygons=[poly],
        peers={},
        my_vel=np.zeros(2),
        unc_mode="directional",
    )
    assert min_clear < 0.0
    assert triggered is True
    assert v_cmd[0] > 0.0  # Pushed outward (+x)


def test_astar_no_diagonal_corner_cutting():
    from config import GRID_COLS, GRID_ROWS
    from models import cell_to_xy

    grid = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.float32)
    # Create a diagonal pinch around cells (5, 5) and (6, 6)
    grid[5, 6] = 2.0
    grid[6, 5] = 2.0
    start = cell_to_xy(5, 5)
    goal = cell_to_xy(6, 6)
    path = compute_astar_path(grid, start, goal)
    # Must not jump directly from (5,5) to (6,6)
    assert len(path) >= 2


def test_headless_simulation_runs():
    for scenario in ("swarm", "corridor"):
        world = SimulationWorld(scenario=scenario, seed=42)
        for _ in range(50):
            world.step(ctrl_mode="CBF-HPI", unc_mode="directional", noisy=True)
        stats = world.get_stats()
        assert 0.0 <= stats["mapped_pct"] <= 100.0
        assert stats["mean_ekf_err"] >= 0.0
        assert stats["avg_ekf_err"] >= 0.0