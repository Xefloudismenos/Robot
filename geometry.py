import math
from typing import Dict, List, Tuple
import numpy as np
from models import Obstacle, Point2D, PolygonObstacle


def signed_area(poly: List[Point2D]) -> float:
    """Compute signed area of a 2D polygon (positive for CCW order)."""
    n = len(poly)
    if n < 3:
        return 0.0
    acc = 0.0
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        acc += x1 * y2 - x2 * y1
    return 0.5 * acc


def polygon_area(poly: List[Point2D]) -> float:
    return abs(signed_area(poly))


def ensure_ccw(poly: List[Point2D]) -> List[Point2D]:
    """Return polygon vertices in counter-clockwise order."""
    return list(poly) if signed_area(poly) >= 0.0 else list(reversed(poly))


def regular_polygon(radius: float, n_sides: int = 24) -> List[Point2D]:
    """Return a CCW regular polygon approximating a disk of given radius."""
    step = 2.0 * math.pi / n_sides
    return [(radius * math.cos(k * step), radius * math.sin(k * step)) for k in range(n_sides)]


def _edge_angle(p1: Point2D, p2: Point2D) -> float:
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    if abs(dy) < 1e-12 and dx >= 0.0:
        return 0.0
    ang = math.atan2(dy, dx)
    return ang if ang >= 0.0 else ang + 2.0 * math.pi


def minkowski_sum_convex(poly_a: List[Point2D], poly_b: List[Point2D]) -> List[Point2D]:
    """Compute the exact O(n + m) Minkowski sum of two convex 2D polygons."""
    if not poly_a or not poly_b:
        return []
    a = ensure_ccw(poly_a)
    b = ensure_ccw(poly_b)

    ia0 = min(range(len(a)), key=lambda idx: (a[idx][1], a[idx][0]))
    ib0 = min(range(len(b)), key=lambda idx: (b[idx][1], b[idx][0]))
    a = a[ia0:] + a[:ia0]
    b = b[ib0:] + b[:ib0]

    n, m = len(a), len(b)
    i, j = 0, 0
    out: List[Point2D] = []

    while i < n or j < m:
        pa = a[i % n]
        pb = b[j % m]
        out.append((pa[0] + pb[0], pa[1] + pb[1]))

        if i < n and j < m:
            ang_a = _edge_angle(a[i % n], a[(i + 1) % n])
            ang_b = _edge_angle(b[j % m], b[(j + 1) % m])
            if ang_a < ang_b - 1e-9:
                i += 1
            elif ang_b < ang_a - 1e-9:
                j += 1
            else:
                i += 1
                j += 1
        elif i < n:
            i += 1
        else:
            j += 1

    return out


def clip_polygon_halfplane(
    poly: List[Point2D],
    ax: float,
    ay: float,
    b: float,
    eps: float = 1e-9,
) -> List[Point2D]:
    """Clip a 2D convex polygon against the half-plane ax * x + ay * y >= b."""
    if not poly:
        return []

    out: List[Point2D] = []
    n = len(poly)
    for i in range(n):
        p1 = poly[i]
        p2 = poly[(i + 1) % n]
        d1 = ax * p1[0] + ay * p1[1] - b
        d2 = ax * p2[0] + ay * p2[1] - b
        in1 = d1 >= -eps
        in2 = d2 >= -eps

        if in1 and in2:
            out.append(p2)
        elif in1 and not in2:
            denom = d1 - d2
            if abs(denom) > eps:
                t = d1 / denom
                out.append((p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1])))
        elif not in1 and in2:
            denom = d1 - d2
            if abs(denom) > eps:
                t = d1 / denom
                out.append((p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1])))
            out.append(p2)

    cleaned: List[Point2D] = []
    for pt in out:
        if not cleaned or math.hypot(pt[0] - cleaned[-1][0], pt[1] - cleaned[-1][1]) > 1e-7:
            cleaned.append(pt)
    if len(cleaned) > 1 and math.hypot(cleaned[0][0] - cleaned[-1][0], cleaned[0][1] - cleaned[-1][1]) <= 1e-7:
        cleaned.pop()
    return cleaned


def point_in_convex_polygon(pt: Point2D, poly: List[Point2D], eps: float = 1e-7) -> bool:
    """Check whether pt lies inside or on the boundary of a non-degenerate convex polygon."""
    n = len(poly)
    if n < 3 or polygon_area(poly) <= 1e-6:
        return False
    px, py = pt
    has_pos = False
    has_neg = False
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        cross = (x2 - x1) * (py - y1) - (y2 - y1) * (px - x1)
        if cross > eps:
            has_pos = True
        elif cross < -eps:
            has_neg = True
        if has_pos and has_neg:
            return False
    return True


def closest_point_on_segment(pt: Point2D, a: Point2D, b: Point2D) -> Point2D:
    """Return the Euclidean projection of pt onto segment ab."""
    abx = b[0] - a[0]
    aby = b[1] - a[1]
    denom = abx * abx + aby * aby
    if denom < 1e-12:
        return a
    t = ((pt[0] - a[0]) * abx + (pt[1] - a[1]) * aby) / denom
    t = max(0.0, min(1.0, t))
    return (a[0] + t * abx, a[1] + t * aby)


def closest_point_on_polygon_boundary(pt: Point2D, poly: List[Point2D]) -> Tuple[Point2D, float, bool]:
    """Return (closest_boundary_pt, euclidean_dist, is_inside) for a convex polygon."""
    inside = point_in_convex_polygon(pt, poly)
    best_pt = poly[0]
    best_d2 = float("inf")
    n = len(poly)
    for i in range(n):
        cand = closest_point_on_segment(pt, poly[i], poly[(i + 1) % n])
        d2 = (pt[0] - cand[0]) ** 2 + (pt[1] - cand[1]) ** 2
        if d2 < best_d2:
            best_d2 = d2
            best_pt = cand
    return best_pt, math.sqrt(best_d2), inside


def outward_normal_from_polygon(
    pt: Point2D,
    cpt: Point2D,
    d: float,
    inside: bool,
    vertices: List[Point2D],
) -> Tuple[float, float]:
    """Compute unit normal pointing outward from a convex polygon at boundary point cpt."""
    if d > 1e-6:
        if inside:
            return (cpt[0] - pt[0]) / d, (cpt[1] - pt[1]) / d
        return (pt[0] - cpt[0]) / d, (pt[1] - cpt[1]) / d
    cx = sum(v[0] for v in vertices) / len(vertices)
    cy = sum(v[1] for v in vertices) / len(vertices)
    dx, dy = cpt[0] - cx, cpt[1] - cy
    norm = math.hypot(dx, dy)
    if norm > 1e-6:
        return dx / norm, dy / norm
    return 1.0, 0.0


def project_point_to_polygon(pt: Point2D, poly: List[Point2D]) -> Point2D:
    """Return the exact minimum-distance point in a 2D convex polygon to pt."""
    if not poly:
        return pt
    if len(poly) == 1:
        return poly[0]
    if len(poly) >= 3 and point_in_convex_polygon(pt, poly):
        return pt

    best_pt = poly[0]
    best_d2 = float("inf")
    edges = 1 if len(poly) == 2 else len(poly)
    for i in range(edges):
        cand = closest_point_on_segment(pt, poly[i], poly[(i + 1) % len(poly)])
        d2 = (pt[0] - cand[0]) ** 2 + (pt[1] - cand[1]) ** 2
        if d2 < best_d2:
            best_d2 = d2
            best_pt = cand
    return best_pt


def ray_polygon_distances(
    ox: float,
    oy: float,
    dx: np.ndarray,
    dy: np.ndarray,
    vertices: List[Point2D],
    max_r: float,
) -> np.ndarray:
    """Vectorized ray-segment intersection distances against a polygon."""
    min_t = np.full_like(dx, max_r, dtype=np.float64)
    n = len(vertices)
    for i in range(n):
        ax, ay = vertices[i]
        bx, by = vertices[(i + 1) % n]
        sx, sy = bx - ax, by - ay
        qx, qy = ax - ox, ay - oy

        denom = dx * sy - dy * sx
        valid_d = np.abs(denom) > 1e-9
        safe_d = np.where(valid_d, denom, 1.0)
        t = (qx * sy - qy * sx) / safe_d
        u = (qx * dy - qy * dx) / safe_d

        hit = valid_d & (t > 0.1) & (t < min_t) & (u >= -1e-7) & (u <= 1.0 + 1e-7)
        min_t = np.where(hit, t, min_t)
    return min_t


def directional_std(P_xy: np.ndarray, nx: float, ny: float) -> float:
    """Project 2x2 position covariance onto unit direction (nx, ny): sqrt(n^T P n)."""
    norm = math.hypot(nx, ny)
    if norm < 1e-9:
        return 0.0
    ux, uy = nx / norm, ny / norm
    var = (
        float(P_xy[0, 0]) * ux * ux
        + 2.0 * float(P_xy[0, 1]) * ux * uy
        + float(P_xy[1, 1]) * uy * uy
    )
    return math.sqrt(max(var, 0.0))


def isotropic_std(P_xy: np.ndarray) -> float:
    """Isotropic position uncertainty upper bound: sqrt(tr(P_xy))."""
    return math.sqrt(max(float(P_xy[0, 0]) + float(P_xy[1, 1]), 0.0))


def uncertainty_pad(
    P_xy: np.ndarray,
    nx: float,
    ny: float,
    unc_mode: str = "directional",
    gain: float = 2.0,
    max_pad: float = 26.0,
) -> float:
    """Compute safety buffer from EKF covariance using directional or isotropic projection."""
    sig = directional_std(P_xy, nx, ny) if unc_mode == "directional" else isotropic_std(P_xy)
    return min(max_pad, gain * sig)


def covariance_ellipse_points(
    cx: float,
    cy: float,
    P_xy: np.ndarray,
    n_sigma: float = 2.0,
    n_pts: int = 24,
    max_axis: float = 48.0,
) -> List[Point2D]:
    """Sample vertices of the rotated n-sigma EKF covariance ellipse."""
    P_sym = 0.5 * (P_xy + P_xy.T)
    eigvals, eigvecs = np.linalg.eigh(P_sym)
    eigvals = np.maximum(eigvals, 1e-4)
    rx = min(max_axis, n_sigma * math.sqrt(float(eigvals[0])))
    ry = min(max_axis, n_sigma * math.sqrt(float(eigvals[1])))
    vx0, vy0 = float(eigvecs[0, 0]), float(eigvecs[1, 0])
    vx1, vy1 = float(eigvecs[0, 1]), float(eigvecs[1, 1])

    pts: List[Point2D] = []
    step = 2.0 * math.pi / n_pts
    for k in range(n_pts):
        ang = k * step
        ca, sa = math.cos(ang), math.sin(ang)
        pts.append((cx + rx * ca * vx0 + ry * sa * vx1, cy + rx * ca * vy0 + ry * sa * vy1))
    return pts


def compute_buffered_voronoi_cell(
    pos: np.ndarray,
    P_xy: np.ndarray,
    peers: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]],
    close_hits_est: List[np.ndarray],
    obstacles: List[Obstacle],
    polygons: List[PolygonObstacle],
    arena_w: float,
    arena_h: float,
    robot_r: float,
    lidar_range: float,
    unc_mode: str = "directional",
) -> List[Point2D]:
    """Construct an Uncertainty-Buffered Voronoi Cell (U-BVC) via half-plane clipping."""
    pad = robot_r + 4.0
    cell: List[Point2D] = [
        (pad, pad),
        (arena_w - pad, pad),
        (arena_w - pad, arena_h - pad),
        (pad, arena_h - pad),
    ]

    px, py = float(pos[0]), float(pos[1])

    # 1. Peer separating bisectors shifted by radius + EKF uncertainty
    peer_items = []
    for _, (p_pos, _, _) in peers.items():
        dx = px - float(p_pos[0])
        dy = py - float(p_pos[1])
        d = math.hypot(dx, dy)
        if d > 1e-6:
            peer_items.append((d, dx / d, dy / d, float(p_pos[0]), float(p_pos[1])))
    peer_items.sort(key=lambda item: item[0])

    for _, nx, ny, qx, qy in peer_items:
        mx, my = 0.5 * (px + qx), 0.5 * (py + qy)
        buf = robot_r + 5.0 + uncertainty_pad(P_xy, nx, ny, unc_mode=unc_mode, gain=1.5, max_pad=22.0)
        b_buf = nx * mx + ny * my + buf
        cand = clip_polygon_halfplane(cell, nx, ny, b_buf)
        if cand:
            cell = cand
        else:
            cand_mid = clip_polygon_halfplane(cell, nx, ny, nx * mx + ny * my)
            if cand_mid:
                cell = cand_mid

    # 2. Local obstacle tangent half-planes (closest threats first)
    obs_planes: List[Tuple[float, float, float, float]] = []

    for pt in close_hits_est:
        dx = px - float(pt[0])
        dy = py - float(pt[1])
        d = math.hypot(dx, dy)
        if 1e-6 < d < 90.0:
            nx, ny = dx / d, dy / d
            margin = robot_r + 7.0 + uncertainty_pad(P_xy, nx, ny, unc_mode=unc_mode, gain=2.0, max_pad=26.0)
            b = nx * float(pt[0]) + ny * float(pt[1]) + margin
            obs_planes.append((d - robot_r, nx, ny, b))

    for poly in polygons:
        cpt, d, inside = closest_point_on_polygon_boundary((px, py), poly.vertices)
        if inside or d < lidar_range:
            nx, ny = outward_normal_from_polygon((px, py), cpt, d, inside, poly.vertices)
            margin = robot_r + 7.0 + uncertainty_pad(P_xy, nx, ny, unc_mode=unc_mode, gain=2.0, max_pad=26.0)
            b = nx * cpt[0] + ny * cpt[1] + margin
            signed_clear = (-d - robot_r) if inside else (d - robot_r)
            obs_planes.append((signed_clear, nx, ny, b))

    for obs in obstacles:
        if not obs.moving:
            continue
        ox = obs.x + obs.vx * 0.25
        oy = obs.y + obs.vy * 0.25
        dx = px - ox
        dy = py - oy
        d = math.hypot(dx, dy)
        if 1e-6 < d < lidar_range:
            nx, ny = dx / d, dy / d
            margin = robot_r + obs.r + 12.0 + uncertainty_pad(P_xy, nx, ny, unc_mode=unc_mode, gain=1.6, max_pad=22.0)
            b = nx * ox + ny * oy + margin
            obs_planes.append((d - robot_r - obs.r, nx, ny, b))

    obs_planes.sort(key=lambda item: item[0])
    for _, nx, ny, b in obs_planes:
        cand = clip_polygon_halfplane(cell, nx, ny, b)
        if cand:
            cell = cand

    return cell