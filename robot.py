import math
import random
from typing import Dict, List, Optional, Tuple
import numpy as np

from config import (
    ACC_V_MAX,
    ACC_W_MAX,
    ARENA_H,
    ARENA_W,
    CELL_PX,
    DT,
    GRID_COLS,
    GRID_ROWS,
    LANDMARK_RANGE,
    LIDAR_MAX_R,
    LOOKAHEAD_L,
    N_RAYS,
    ROBOT_R,
    V_MAX,
    W_MAX,
)
from geometry import compute_buffered_voronoi_cell, ray_polygon_distances
from models import GoalNode, Landmark, Obstacle, Point2D, PolygonObstacle, cell_to_xy, wrap_angle, xy_to_cell
from planners import (
    compute_apf_velocity,
    compute_astar_path,
    compute_bvc_velocity,
    compute_cbf_hpi_velocity,
    segment_free,
)


class DiffDriveRobot:
    def __init__(self, rid: int, x: float, y: float, theta: float, color: str):
        self.rid = rid
        self.color = color

        self.true_pose = np.array([x, y, theta], dtype=np.float64)
        self.est_pose = np.array([x, y, theta], dtype=np.float64)
        self.P = np.diag([4.0, 4.0, 0.015])

        self.v = 0.0
        self.w = 0.0

        self.occ_grid = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.float32)
        self.ray_rel_angles = np.linspace(0.0, 2.0 * math.pi, N_RAYS, endpoint=False)
        self.lidar_vis: List[Tuple[float, float, bool]] = []
        self.close_hits_est: List[np.ndarray] = []

        self.waypoints: List[Point2D] = []
        self.bvc_cell: List[Point2D] = []
        self.replan_cd = 0
        self.safety_triggered = False
        self.safety_count = 0
        self.min_clear_seen = 999.0
        self.energy = 0.0
        self.speed_scale = 1.0
        self.risk_ema = 0.0
        self.trail: List[Point2D] = []

        self.goal_id: Optional[int] = None
        # peer_id -> (est_xy, est_vel, P_xy)
        self.peers: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    @property
    def pos_err(self) -> float:
        return float(np.linalg.norm(self.true_pose[:2] - self.est_pose[:2]))

    def est_velocity_vec(self) -> np.ndarray:
        th = self.est_pose[2]
        return np.array([self.v * math.cos(th), self.v * math.sin(th)], dtype=np.float64)

    def sense_lidar(
        self,
        obstacles: List[Obstacle],
        polygons: List[PolygonObstacle],
        noisy: bool,
    ) -> None:
        """Simulate 360-degree LiDAR raycasting against walls, circles, and convex polygons."""
        tx, ty, tth = self.true_pose
        ex, ey, eth = self.est_pose

        world_ang = tth + self.ray_rel_angles
        dx = np.cos(world_ang)
        dy = np.sin(world_ang)

        safe_dx = np.where(np.abs(dx) > 1e-6, dx, 1.0)
        safe_dy = np.where(np.abs(dy) > 1e-6, dy, 1.0)
        rx = np.where(dx > 1e-6, (ARENA_W - tx) / safe_dx, np.where(dx < -1e-6, -tx / safe_dx, LIDAR_MAX_R))
        ry = np.where(dy > 1e-6, (ARENA_H - ty) / safe_dy, np.where(dy < -1e-6, -ty / safe_dy, LIDAR_MAX_R))

        ranges = np.minimum(LIDAR_MAX_R, np.minimum(np.maximum(rx, 0.1), np.maximum(ry, 0.1)))
        hit_flag = ranges < (LIDAR_MAX_R - 0.5)
        hit_dynamic = np.zeros(N_RAYS, dtype=bool)
        hit_poly = np.zeros(N_RAYS, dtype=bool)

        for obs in obstacles:
            ocx = tx - obs.x
            ocy = ty - obs.y
            b = dx * ocx + dy * ocy
            c = ocx * ocx + ocy * ocy - obs.r * obs.r
            disc = b * b - c
            valid = disc >= 0.0
            if np.any(valid):
                t1 = -b - np.sqrt(np.maximum(disc, 0.0))
                closer = valid & (t1 > 0.1) & (t1 < ranges)
                ranges = np.where(closer, t1, ranges)
                hit_flag |= closer
                hit_dynamic = np.where(closer, obs.moving, hit_dynamic)

        for poly in polygons:
            t_poly = ray_polygon_distances(float(tx), float(ty), dx, dy, poly.vertices, LIDAR_MAX_R)
            closer = t_poly < ranges
            if np.any(closer):
                ranges = np.where(closer, t_poly, ranges)
                hit_flag |= closer
                hit_dynamic = np.where(closer, False, hit_dynamic)
                hit_poly |= closer

        meas_ranges = ranges.copy()
        if noisy:
            meas_ranges = np.clip(meas_ranges + np.random.normal(0.0, 2.2, size=N_RAYS), 1.0, LIDAR_MAX_R)

        self.lidar_vis.clear()
        self.close_hits_est.clear()

        for i in range(N_RAYS):
            r_true = float(ranges[i])
            r_meas = float(meas_ranges[i])
            is_hit = bool(hit_flag[i])

            self.lidar_vis.append((tx + dx[i] * r_true, ty + dy[i] * r_true, is_hit))

            est_ang = eth + self.ray_rel_angles[i]
            edx, edy = math.cos(est_ang), math.sin(est_ang)
            hx = ex + edx * r_meas
            hy = ey + edy * r_meas

            n_steps = max(2, int(r_meas / (CELL_PX * 0.65)))
            for s in range(1, n_steps):
                frac = s / n_steps
                gx, gy = xy_to_cell(ex + edx * r_meas * frac, ey + edy * r_meas * frac)
                self.occ_grid[gy, gx] = max(-3.5, self.occ_grid[gy, gx] - 0.18)

            if is_hit:
                # Exclude polygons and moving obstacles to avoid duplicate constraints
                if r_meas < 95.0 and not hit_poly[i] and not hit_dynamic[i]:
                    self.close_hits_est.append(np.array([hx, hy], dtype=np.float64))
                if not hit_dynamic[i]:
                    gx, gy = xy_to_cell(hx, hy)
                    self.occ_grid[gy, gx] = min(4.0, self.occ_grid[gy, gx] + 0.85)

    def ekf_update_landmarks(self, landmarks: List[Landmark], noisy: bool) -> int:
        """Range-bearing EKF measurement update using Joseph-form covariance update."""
        tx, ty, tth = self.true_pose
        updates = 0
        R = np.diag([9.0, 0.004]) if noisy else np.diag([0.5, 0.0005])

        for lm in landmarks:
            true_dx = lm.x - tx
            true_dy = lm.y - ty
            true_r = math.hypot(true_dx, true_dy)
            if true_r > LANDMARK_RANGE or true_r < 5.0:
                continue

            true_b = wrap_angle(math.atan2(true_dy, true_dx) - tth)
            if noisy:
                z_r = true_r + random.gauss(0.0, 2.5)
                z_b = wrap_angle(true_b + random.gauss(0.0, 0.045))
            else:
                z_r, z_b = true_r, true_b

            ex, ey, eth = self.est_pose
            dx = lm.x - ex
            dy = lm.y - ey
            q = max(dx * dx + dy * dy, 1e-4)
            r_hat = math.sqrt(q)
            b_hat = wrap_angle(math.atan2(dy, dx) - eth)

            y_res = np.array([z_r - r_hat, wrap_angle(z_b - b_hat)], dtype=np.float64)
            H = np.array([
                [-dx / r_hat, -dy / r_hat, 0.0],
                [dy / q, -dx / q, -1.0],
            ], dtype=np.float64)

            S = H @ self.P @ H.T + R
            try:
                K = self.P @ H.T @ np.linalg.inv(S)
            except np.linalg.LinAlgError:
                continue

            self.est_pose = self.est_pose + K @ y_res
            self.est_pose[2] = wrap_angle(self.est_pose[2])

            I_KH = np.eye(3) - K @ H
            self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T
            updates += 1

        return updates

    def merge_peer_map(self, peer_grid: np.ndarray) -> int:
        """Adopt cells where a neighbor holds higher occupancy confidence."""
        mask = np.abs(peer_grid) > (np.abs(self.occ_grid) + 0.28)
        n = int(np.sum(mask))
        if n > 0:
            self.occ_grid = np.where(mask, peer_grid * 0.94, self.occ_grid)
        return n

    def bid_for_goal(self, goal: GoalNode) -> float:
        """Compute auction bid cost based on distance, heading alignment, and availability."""
        d = math.hypot(goal.x - self.est_pose[0], goal.y - self.est_pose[1])
        busy = 250.0 if self.goal_id is not None else 0.0
        desired_th = math.atan2(goal.y - self.est_pose[1], goal.x - self.est_pose[0])
        turn_pen = 18.0 * abs(wrap_angle(desired_th - self.est_pose[2]))
        return d + busy + turn_pen

    def _pick_frontier(self) -> Point2D:
        """Select an unexplored cell adjacent to known free space."""
        free = self.occ_grid < -0.35
        unk = np.abs(self.occ_grid) <= 0.25
        adj_free = np.zeros_like(free)
        adj_free[1:, :] |= free[:-1, :]
        adj_free[:-1, :] |= free[1:, :]
        adj_free[:, 1:] |= free[:, :-1]
        adj_free[:, :-1] |= free[:, 1:]

        frontiers = np.argwhere(unk & adj_free)
        if len(frontiers) > 0:
            sample = frontiers[np.random.choice(len(frontiers), size=min(8, len(frontiers)), replace=False)]
            best = min(
                sample,
                key=lambda rc: math.hypot(
                    (rc[1] + 0.5) * CELL_PX - self.est_pose[0],
                    (rc[0] + 0.5) * CELL_PX - self.est_pose[1],
                ),
            )
            return cell_to_xy(int(best[1]), int(best[0]))
        return random.uniform(60, ARENA_W - 60), random.uniform(60, ARENA_H - 60)

    def compute_and_step(
        self,
        goal: Optional[GoalNode],
        obstacles: List[Obstacle],
        polygons: List[PolygonObstacle],
        ctrl_mode: str,
        unc_mode: str,
        noisy: bool,
        compute_bvc: bool = False,
    ) -> None:
        """Run global A* planning, geometric safety filtering, and kinematic integration."""
        self.safety_triggered = False
        ex, ey, eth = self.est_pose

        if goal is None:
            if not self.waypoints or math.hypot(self.waypoints[0][0] - ex, self.waypoints[0][1] - ey) < 25.0:
                fx, fy = self._pick_frontier()
                self.waypoints = compute_astar_path(self.occ_grid, (ex, ey), (fx, fy))
            wp = self.waypoints[0]
            v_des_mag = V_MAX * 0.65 * self.speed_scale
        else:
            self.replan_cd -= 1
            need_plan = (self.replan_cd <= 0) or (not self.waypoints)
            if not need_plan and not segment_free(self.occ_grid > 0.65, (ex, ey), self.waypoints[0]):
                need_plan = True
            if need_plan:
                self.waypoints = compute_astar_path(self.occ_grid, (ex, ey), (goal.x, goal.y))
                self.replan_cd = 12
            while len(self.waypoints) > 1 and math.hypot(self.waypoints[0][0] - ex, self.waypoints[0][1] - ey) < 22.0:
                self.waypoints.pop(0)
            wp = self.waypoints[0] if self.waypoints else (goal.x, goal.y)
            d_goal = math.hypot(goal.x - ex, goal.y - ey)
            v_des_mag = min(V_MAX * self.speed_scale, max(30.0, d_goal * 2.0))

        # Only build U-BVC when required by the controller or UI visualization
        if ctrl_mode == "U-BVC" or compute_bvc:
            self.bvc_cell = compute_buffered_voronoi_cell(
                pos=self.est_pose[:2],
                P_xy=self.P[:2, :2],
                peers=self.peers,
                close_hits_est=self.close_hits_est,
                obstacles=obstacles,
                polygons=polygons,
                arena_w=ARENA_W,
                arena_h=ARENA_H,
                robot_r=ROBOT_R,
                lidar_range=LIDAR_MAX_R,
                unc_mode=unc_mode,
            )
        else:
            self.bvc_cell = []

        lx = ex + LOOKAHEAD_L * math.cos(eth)
        ly = ey + LOOKAHEAD_L * math.sin(eth)
        l_pos = np.array([lx, ly], dtype=np.float64)

        to_wp = np.array([wp[0] - lx, wp[1] - ly], dtype=np.float64)
        d_wp = float(np.linalg.norm(to_wp))
        v_nom = (to_wp / (d_wp + 1e-6)) * v_des_mag if d_wp > 1.0 else np.zeros(2)

        if ctrl_mode == "CBF-HPI":
            v_cmd_2d, min_clear, self.safety_triggered = compute_cbf_hpi_velocity(
                l_pos=l_pos,
                v_nom=v_nom,
                theta=eth,
                P_xy=self.P[:2, :2],
                close_hits_est=self.close_hits_est,
                obstacles=obstacles,
                polygons=polygons,
                peers=self.peers,
                my_vel=self.est_velocity_vec(),
                unc_mode=unc_mode,
            )
            if self.safety_triggered:
                self.safety_count += 1
        elif ctrl_mode == "U-BVC":
            v_cmd_2d, min_clear, self.safety_triggered = compute_bvc_velocity(
                est_xy=self.est_pose[:2],
                l_pos=l_pos,
                wp=wp,
                v_des_mag=v_des_mag,
                bvc_cell=self.bvc_cell,
                close_hits_est=self.close_hits_est,
                obstacles=obstacles,
                polygons=polygons,
                peers=self.peers,
            )
            if self.safety_triggered:
                self.safety_count += 1
        else:
            v_cmd_2d, min_clear = compute_apf_velocity(
                l_pos=l_pos,
                v_nom=v_nom,
                close_hits_est=self.close_hits_est,
                obstacles=obstacles,
                polygons=polygons,
                peers=self.peers,
            )

        self.min_clear_seen = min(self.min_clear_seen, min_clear)
        near_evt = 1.0 if min_clear < 15.0 else 0.0
        self.risk_ema = 0.94 * self.risk_ema + 0.06 * near_evt
        self.speed_scale = float(np.clip(0.95 * self.speed_scale + 0.05 * (1.12 - 0.42 * self.risk_ema), 0.65, 1.12))

        c_th, s_th = math.cos(eth), math.sin(eth)
        v_target = float(np.clip(c_th * v_cmd_2d[0] + s_th * v_cmd_2d[1], -0.35 * V_MAX, V_MAX))
        w_target = float(np.clip((-s_th * v_cmd_2d[0] + c_th * v_cmd_2d[1]) / LOOKAHEAD_L, -W_MAX, W_MAX))

        dv = float(np.clip(v_target - self.v, -ACC_V_MAX * DT, ACC_V_MAX * DT))
        dw = float(np.clip(w_target - self.w, -ACC_W_MAX * DT, ACC_W_MAX * DT))
        self.v += dv
        self.w += dw
        self.energy += ((dv / DT) ** 2 * 1e-4 + (dw / DT) ** 2 * 0.25) * DT

        # Ground-truth kinematic integration
        tx, ty, tth = self.true_pose
        tx = float(np.clip(tx + self.v * math.cos(tth) * DT, ROBOT_R + 2, ARENA_W - ROBOT_R - 2))
        ty = float(np.clip(ty + self.v * math.sin(tth) * DT, ROBOT_R + 2, ARENA_H - ROBOT_R - 2))
        tth = wrap_angle(tth + self.w * DT)
        self.true_pose[:] = [tx, ty, tth]

        # Body-frame differential-drive EKF prediction (anisotropic longitudinal wheel slip)
        if noisy:
            sig_v = 0.22 * abs(self.v) + 3.2
            sig_w = 0.03 * abs(self.w) + 0.018
            v_odo = self.v + random.gauss(0.0, sig_v)
            w_odo = self.w + random.gauss(0.0, sig_w)
            Q_min = np.diag([0.04, 0.04, 1e-5])
        else:
            sig_v, sig_w = 0.2, 0.005
            v_odo, w_odo = self.v, self.w
            Q_min = np.diag([0.005, 0.005, 1e-6])

        ex2 = float(np.clip(ex + v_odo * c_th * DT, ROBOT_R, ARENA_W - ROBOT_R))
        ey2 = float(np.clip(ey + v_odo * s_th * DT, ROBOT_R, ARENA_H - ROBOT_R))
        eth2 = wrap_angle(eth + w_odo * DT)
        self.est_pose[:] = [ex2, ey2, eth2]

        F = np.array([
            [1.0, 0.0, -v_odo * s_th * DT],
            [0.0, 1.0, v_odo * c_th * DT],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        G = np.array([
            [c_th * DT, 0.0],
            [s_th * DT, 0.0],
            [0.0, DT],
        ], dtype=np.float64)
        M = np.diag([sig_v * sig_v, sig_w * sig_w])
        self.P = F @ self.P @ F.T + G @ M @ G.T + Q_min

        self.trail.append((tx, ty))
        if len(self.trail) > 55:
            self.trail.pop(0)