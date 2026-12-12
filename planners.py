import heapq
import math
from typing import Dict, List, Optional, Tuple
import numpy as np
from config import (
    CELL_PX,
    GRID_COLS,
    GRID_ROWS,
    LIDAR_MAX_R,
    LOOKAHEAD_L,
    ROBOT_R,
    V_MAX,
    W_MAX,
)
from geometry import (
    clip_polygon_halfplane,
    closest_point_on_polygon_boundary,
    outward_normal_from_polygon,
    point_in_convex_polygon,
    project_point_to_polygon,
    uncertainty_pad,
)
from models import Obstacle, Point2D, PolygonObstacle, cell_to_xy, xy_to_cell


def segment_free(occ_mask: np.ndarray, p0: Point2D, p1: Point2D) -> bool:
    """Check if the straight line segment between p0 and p1 is obstacle-free."""
    dist = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
    steps = max(2, int(dist / (CELL_PX * 0.45)))
    for k in range(1, steps):
        t = k / steps
        px = p0[0] + t * (p1[0] - p0[0])
        py = p0[1] + t * (p1[1] - p0[1])
        gx, gy = xy_to_cell(px, py)
        if occ_mask[gy, gx]:
            return False
    return True


def compute_astar_path(
    log_odds: np.ndarray,
    start_xy: Point2D,
    goal_xy: Point2D,
) -> List[Point2D]:
    """Compute an 8-connected A* path on the occupancy grid with corner-cutting prevention."""
    occ = log_odds > 0.65

    # 1-cell obstacle inflation for robot footprint clearance
    infl = occ.copy()
    infl[1:, :] |= occ[:-1, :]
    infl[:-1, :] |= occ[1:, :]
    infl[:, 1:] |= occ[:, :-1]
    infl[:, :-1] |= occ[:, 1:]

    s_cell = xy_to_cell(*start_xy)
    g_cell = xy_to_cell(*goal_xy)

    def run_search(mask: np.ndarray) -> Optional[List[Tuple[int, int]]]:
        pq = [(0.0, 0, s_cell)]
        parent: Dict[Tuple[int, int], Tuple[int, int]] = {}
        g_cost = {s_cell: 0.0}
        tie = 0
        neighbors = [
            (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
            (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414),
        ]
        while pq:
            _, _, cur = heapq.heappop(pq)
            if cur == g_cell:
                path = [cur]
                while cur in parent:
                    cur = parent[cur]
                    path.append(cur)
                path.reverse()
                return path

            cx, cy = cur
            for dx, dy, step_cost in neighbors:
                nx, ny = cx + dx, cy + dy
                if not (0 <= nx < GRID_COLS and 0 <= ny < GRID_ROWS):
                    continue
                if (nx, ny) not in (s_cell, g_cell) and mask[ny, nx]:
                    continue
                # Prevent diagonal corner-cutting between adjacent occupied cells
                if dx != 0 and dy != 0:
                    if ((cx + dx, cy) not in (s_cell, g_cell) and mask[cy, cx + dx]) or (
                        (cx, cy + dy) not in (s_cell, g_cell) and mask[cy + dy, cx]
                    ):
                        continue

                new_g = g_cost[cur] + step_cost
                if new_g < g_cost.get((nx, ny), 1e9):
                    parent[(nx, ny)] = cur
                    g_cost[(nx, ny)] = new_g
                    tie += 1
                    h = math.hypot(g_cell[0] - nx, g_cell[1] - ny)
                    heapq.heappush(pq, (new_g + h, tie, (nx, ny)))
        return None

    used_mask = infl
    cells = run_search(infl)
    if cells is None:
        used_mask = occ
        cells = run_search(occ)
    if not cells:
        return [goal_xy]

    raw_pts = [start_xy] + [cell_to_xy(cx, cy) for cx, cy in cells[1:-1]] + [goal_xy]
    smooth = [raw_pts[0]]
    i = 0
    while i < len(raw_pts) - 1:
        j = len(raw_pts) - 1
        while j > i + 1:
            if segment_free(used_mask, raw_pts[i], raw_pts[j]):
                break
            j -= 1
        smooth.append(raw_pts[j])
        i = j

    return smooth[1:]


def _min_clearance(
    l_pos: np.ndarray,
    close_hits_est: List[np.ndarray],
    obstacles: List[Obstacle],
    polygons: List[PolygonObstacle],
    peers: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> float:
    """Compute minimum estimated surface clearance to obstacles, polygons, and peers."""
    min_clear = 999.0
    for pt in close_hits_est:
        d = float(np.linalg.norm(l_pos - pt))
        min_clear = min(min_clear, d - ROBOT_R)
    for poly in polygons:
        _, d, inside = closest_point_on_polygon_boundary((float(l_pos[0]), float(l_pos[1])), poly.vertices)
        min_clear = min(min_clear, (-d - ROBOT_R) if inside else (d - ROBOT_R))
    for obs in obstacles:
        if obs.moving:
            d = float(np.linalg.norm(l_pos - np.array([obs.x, obs.y])))
            if d < LIDAR_MAX_R:
                min_clear = min(min_clear, d - ROBOT_R - obs.r)
    for _, (p_pos, _, _) in peers.items():
        d = float(np.linalg.norm(l_pos - p_pos))
        min_clear = min(min_clear, d - 2.0 * ROBOT_R)
    return min_clear


def _kinematic_velocity_polygon(theta: float) -> List[Point2D]:
    """Exact feasible lookahead velocity box for diff-drive limits (v in [-0.35 V_MAX, V_MAX], |w| <= W_MAX)."""
    v_min = -0.35 * V_MAX
    v_max = V_MAX
    vy_max = LOOKAHEAD_L * W_MAX
    c_th, s_th = math.cos(theta), math.sin(theta)
    body_verts = [
        (v_min, -vy_max),
        (v_max, -vy_max),
        (v_max, vy_max),
        (v_min, vy_max),
    ]
    return [(c_th * vx - s_th * vy, s_th * vx + c_th * vy) for vx, vy in body_verts]


def compute_cbf_hpi_velocity(
    l_pos: np.ndarray,
    v_nom: np.ndarray,
    theta: float,
    P_xy: np.ndarray,
    close_hits_est: List[np.ndarray],
    obstacles: List[Obstacle],
    polygons: List[PolygonObstacle],
    peers: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]],
    my_vel: np.ndarray,
    unc_mode: str = "directional",
) -> Tuple[np.ndarray, float, bool]:
    """
    Exact 2D CBF-QP solved via Half-Plane Intersection (HPI).

    Clips the kinematically feasible differential-drive lookahead velocity box
    against linear CBF half-planes a^T v >= b in clearance-priority order and
    projects v_nom onto the resulting convex polygon.
    """
    min_clear = _min_clearance(l_pos, close_hits_est, obstacles, polygons, peers)
    constraints: List[Tuple[float, float, float, float]] = []

    for pt in close_hits_est:
        rel = l_pos - pt
        d = float(np.linalg.norm(rel))
        if d < 1e-6:
            continue
        nx, ny = float(rel[0] / d), float(rel[1] / d)
        pad = uncertainty_pad(P_xy, nx, ny, unc_mode=unc_mode, gain=2.0, max_pad=26.0)
        r_safe = ROBOT_R + 7.0 + pad
        if d < r_safe + 48.0:
            h = d * d - r_safe * r_safe
            constraints.append((d - ROBOT_R, 2.0 * float(rel[0]), 2.0 * float(rel[1]), -2.6 * h))

    for poly in polygons:
        l_pt = (float(l_pos[0]), float(l_pos[1]))
        cpt, d, inside = closest_point_on_polygon_boundary(l_pt, poly.vertices)
        if inside:
            nx, ny = outward_normal_from_polygon(l_pt, cpt, d, True, poly.vertices)
            pad = uncertainty_pad(P_xy, nx, ny, unc_mode=unc_mode, gain=2.0, max_pad=26.0)
            r_safe = ROBOT_R + 7.0 + pad
            # Linear escape barrier pushing strictly outward from the polygon
            constraints.append((-d - ROBOT_R, nx, ny, 2.6 * (d + r_safe)))
        elif 1e-6 < d < LIDAR_MAX_R:
            rx = l_pt[0] - cpt[0]
            ry = l_pt[1] - cpt[1]
            nx, ny = rx / d, ry / d
            pad = uncertainty_pad(P_xy, nx, ny, unc_mode=unc_mode, gain=2.0, max_pad=26.0)
            r_safe = ROBOT_R + 7.0 + pad
            if d < r_safe + 48.0:
                h = d * d - r_safe * r_safe
                constraints.append((d - ROBOT_R, 2.0 * rx, 2.0 * ry, -2.6 * h))

    for obs in obstacles:
        if not obs.moving:
            continue
        rel = l_pos - np.array([obs.x, obs.y], dtype=np.float64)
        d = float(np.linalg.norm(rel))
        if 1e-6 < d < LIDAR_MAX_R:
            nx, ny = float(rel[0] / d), float(rel[1] / d)
            pad = uncertainty_pad(P_xy, nx, ny, unc_mode=unc_mode, gain=1.6, max_pad=22.0)
            r_safe = ROBOT_R + obs.r + 12.0 + pad
            h = d * d - r_safe * r_safe
            ax, ay = 2.0 * float(rel[0]), 2.0 * float(rel[1])
            b = ax * obs.vx + ay * obs.vy - 3.0 * h
            constraints.append((d - ROBOT_R - obs.r, ax, ay, b))

    for _, (p_pos, p_vel, p_cov) in peers.items():
        rel = l_pos - p_pos
        d = float(np.linalg.norm(rel))
        if d < 1e-6:
            continue
        nx, ny = float(rel[0] / d), float(rel[1] / d)
        pad = uncertainty_pad(P_xy + p_cov, nx, ny, unc_mode=unc_mode, gain=1.4, max_pad=24.0)
        r_safe = 2.0 * ROBOT_R + 10.0 + pad
        if d < r_safe + 65.0:
            h = d * d - r_safe * r_safe
            ax, ay = 2.0 * float(rel[0]), 2.0 * float(rel[1])
            v_mid = 0.5 * (my_vel + p_vel)
            b = ax * float(v_mid[0]) + ay * float(v_mid[1]) - 1.8 * h
            constraints.append((d - 2.0 * ROBOT_R, ax, ay, b))

    if not constraints:
        return v_nom.copy(), min_clear, False

    constraints.sort(key=lambda item: item[0])
    v_poly = _kinematic_velocity_polygon(theta)
    v_nom_pt = (float(v_nom[0]), float(v_nom[1]))
    # Check against the unclipped kinematic box so pure kinematic saturation isn't miscounted as safety
    v_nom_kin = project_point_to_polygon(v_nom_pt, v_poly)

    for _, ax, ay, b in constraints:
        cand = clip_polygon_halfplane(v_poly, ax, ay, b)
        if cand:
            v_poly = cand
        elif v_poly:
            max_val = max(ax * vx + ay * vy for vx, vy in v_poly)
            cand_rel = clip_polygon_halfplane(v_poly, ax, ay, max_val - 0.5)
            if cand_rel:
                v_poly = cand_rel

    if point_in_convex_polygon(v_nom_kin, v_poly):
        return np.array(v_nom_kin, dtype=np.float64), min_clear, False

    proj = project_point_to_polygon(v_nom_kin, v_poly)
    v_cmd = np.array(proj, dtype=np.float64)

    # Symmetry-breaking inside the exact safe velocity polygon
    nom_mag = float(np.linalg.norm(v_nom))
    if nom_mag > 15.0 and float(np.linalg.norm(v_cmd)) < 0.25 * nom_mag:
        ca, sa = math.cos(0.65), math.sin(0.65)
        v_rot = (ca * v_nom_pt[0] - sa * v_nom_pt[1], sa * v_nom_pt[0] + ca * v_nom_pt[1])
        v_cmd = np.array(project_point_to_polygon(v_rot, v_poly), dtype=np.float64)

    return v_cmd, min_clear, True


def compute_bvc_velocity(
    est_xy: np.ndarray,
    l_pos: np.ndarray,
    wp: Point2D,
    v_des_mag: float,
    bvc_cell: List[Point2D],
    close_hits_est: List[np.ndarray],
    obstacles: List[Obstacle],
    polygons: List[PolygonObstacle],
    peers: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> Tuple[np.ndarray, float, bool]:
    """Navigate by projecting the desired waypoint onto the robot's convex U-BVC cell."""
    min_clear = _min_clearance(l_pos, close_hits_est, obstacles, polygons, peers)
    if not bvc_cell:
        to_wp = np.array([wp[0] - l_pos[0], wp[1] - l_pos[1]], dtype=np.float64)
        d = float(np.linalg.norm(to_wp))
        v_cmd = (to_wp / (d + 1e-6)) * min(v_des_mag, V_MAX) if d > 1.0 else np.zeros(2)
        return v_cmd, min_clear, False

    safe_wp = project_point_to_polygon(wp, bvc_cell)
    triggered = math.hypot(safe_wp[0] - wp[0], safe_wp[1] - wp[1]) > 1.0

    to_safe = np.array([safe_wp[0] - l_pos[0], safe_wp[1] - l_pos[1]], dtype=np.float64)
    d_safe = float(np.linalg.norm(to_safe))
    d_wp = math.hypot(wp[0] - float(est_xy[0]), wp[1] - float(est_xy[1]))

    # Right-hand tangent probe along blocking Voronoi boundary
    if triggered and d_wp > 24.0 and d_safe < 10.0:
        ux = (wp[0] - float(est_xy[0])) / (d_wp + 1e-6)
        uy = (wp[1] - float(est_xy[1])) / (d_wp + 1e-6)
        ca, sa = math.cos(1.05), math.sin(1.05)
        probe = (
            float(est_xy[0]) + 45.0 * (ca * ux - sa * uy),
            float(est_xy[1]) + 45.0 * (sa * ux + ca * uy),
        )
        safe_wp = project_point_to_polygon(probe, bvc_cell)
        to_safe = np.array([safe_wp[0] - l_pos[0], safe_wp[1] - l_pos[1]], dtype=np.float64)
        d_safe = float(np.linalg.norm(to_safe))

    if d_safe < 1.5:
        return np.zeros(2, dtype=np.float64), min_clear, triggered

    speed = min(v_des_mag, V_MAX, max(22.0, d_safe * 3.2))
    return (to_safe / d_safe) * speed, min_clear, triggered


def compute_apf_velocity(
    l_pos: np.ndarray,
    v_nom: np.ndarray,
    close_hits_est: List[np.ndarray],
    obstacles: List[Obstacle],
    polygons: List[PolygonObstacle],
    peers: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> Tuple[np.ndarray, float]:
    """Compute repulsive velocity using classical Artificial Potential Fields."""
    rep = np.zeros(2, dtype=np.float64)
    min_clear = _min_clearance(l_pos, close_hits_est, obstacles, polygons, peers)
    d0 = 58.0

    for pt in close_hits_est:
        rel = l_pos - pt
        d = max(float(np.linalg.norm(rel)), 4.0)
        if d < d0:
            mag = 42000.0 * (1.0 / d - 1.0 / d0) / (d * d)
            rep += (rel / d) * min(mag, 140.0)

    for poly in polygons:
        l_pt = (float(l_pos[0]), float(l_pos[1]))
        cpt, d, inside = closest_point_on_polygon_boundary(l_pt, poly.vertices)
        if inside:
            nx, ny = outward_normal_from_polygon(l_pt, cpt, d, True, poly.vertices)
            rep += np.array([nx, ny], dtype=np.float64) * 140.0
        elif d < d0:
            d_eff = max(d, 4.0)
            rel = l_pos - np.array(cpt, dtype=np.float64)
            mag = 42000.0 * (1.0 / d_eff - 1.0 / d0) / (d_eff * d_eff)
            rep += (rel / max(d, 1e-6)) * min(mag, 140.0)

    for obs in obstacles:
        if not obs.moving:
            continue
        rel = l_pos - np.array([obs.x, obs.y], dtype=np.float64)
        d_center = float(np.linalg.norm(rel))
        d_surf = max(d_center - obs.r, 4.0)
        if d_center < LIDAR_MAX_R and d_surf < d0:
            mag = 42000.0 * (1.0 / d_surf - 1.0 / d0) / (d_surf * d_surf)
            rep += (rel / max(d_center, 1e-6)) * min(mag, 140.0)

    for _, (p_pos, _, _) in peers.items():
        rel = l_pos - p_pos
        d = max(float(np.linalg.norm(rel)), 6.0)
        if d < d0 + 15.0:
            mag = 50000.0 * (1.0 / d - 1.0 / (d0 + 15.0)) / (d * d)
            rep += (rel / d) * min(mag, 140.0)

    v_cmd = v_nom + rep
    mag = float(np.linalg.norm(v_cmd))
    if mag > V_MAX:
        v_cmd = (v_cmd / mag) * V_MAX
    return v_cmd, min_clear