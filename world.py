import csv
import math
import random
import time
from typing import Dict, List, Optional, Tuple
import numpy as np

from config import (
    ARENA_H,
    ARENA_W,
    COMM_RADIUS,
    DT,
    PACKET_DROP_PROB,
    ROBOT_COLORS,
    ROBOT_POLY_SIDES,
    ROBOT_R,
)
from geometry import (
    closest_point_on_polygon_boundary,
    ensure_ccw,
    minkowski_sum_convex,
    regular_polygon,
)
from models import GoalNode, Landmark, Obstacle, Point2D, PolygonObstacle
from robot import DiffDriveRobot


class SimulationWorld:
    """Headless multi-robot simulation engine supporting swarm and narrow-corridor scenarios."""

    def __init__(self, scenario: str = "swarm", seed: Optional[int] = None):
        self.scenario = scenario
        self.tick_idx = 0
        self.pkts_ok = 0
        self.pkts_drop = 0
        self.map_syncs = 0
        self.collisions = 0
        self.goals_done = 0
        self.next_gid = 1

        self.obstacles: List[Obstacle] = []
        self.polygons: List[PolygonObstacle] = []
        self.cspace_polygons: List[List[Point2D]] = []
        self.landmarks: List[Landmark] = []
        self.goals: List[GoalNode] = []
        self.robots: List[DiffDriveRobot] = []
        self.links: List[Tuple[int, int, str]] = []
        self.logs: List[str] = []
        self.metrics_history: List[Tuple] = []

        self.reset(scenario=scenario, seed=seed)

    def _log(self, line: str) -> None:
        self.logs.append(line)
        if len(self.logs) > 45:
            self.logs.pop(0)

    def _rebuild_cspace(self) -> None:
        robot_poly = regular_polygon(ROBOT_R, ROBOT_POLY_SIDES)
        self.cspace_polygons = [
            minkowski_sum_convex(p.vertices, robot_poly) for p in self.polygons
        ]

    def reset(self, scenario: Optional[str] = None, seed: Optional[int] = None) -> None:
        if scenario is not None:
            self.scenario = scenario
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        self.tick_idx = 0
        self.pkts_ok = 0
        self.pkts_drop = 0
        self.map_syncs = 0
        self.collisions = 0
        self.goals_done = 0
        self.next_gid = 1
        self.links.clear()
        self.logs.clear()
        self.metrics_history.clear()

        if self.scenario == "corridor":
            # Landmark-sparse narrow passage: longitudinal EKF variance grows along x
            self.landmarks = [
                Landmark(1, 105, 180),
                Landmark(2, 105, 420),
                Landmark(3, 695, 180),
                Landmark(4, 695, 420),
            ]
            self.obstacles = []
            self.polygons = [
                PolygonObstacle(ensure_ccw([(245, 0), (555, 0), (555, 257), (245, 257)])),
                PolygonObstacle(ensure_ccw([(245, 343), (555, 343), (555, 600), (245, 600)])),
            ]
            init_poses = [
                (95, 285, 0.0),
                (95, 325, 0.0),
                (705, 275, math.pi),
                (705, 315, math.pi),
            ]
            self.robots = [
                DiffDriveRobot(i + 1, x, y, th, ROBOT_COLORS[i])
                for i, (x, y, th) in enumerate(init_poses)
            ]
            self.goals = [
                GoalNode(1, 695, 285),
                GoalNode(2, 105, 315),
                GoalNode(3, 695, 320),
            ]
            self.next_gid = 4
            self._rebuild_cspace()
            self._log("init: narrow corridor ablation (86 px width)")
        else:
            self.landmarks = [
                Landmark(1, 130, 120),
                Landmark(2, 670, 120),
                Landmark(3, 400, 300),
                Landmark(4, 130, 480),
                Landmark(5, 670, 480),
                Landmark(6, 400, 80),
                Landmark(7, 400, 520),
            ]
            self.obstacles = [
                Obstacle(245, 195, 30),
                Obstacle(535, 375, 34),
                Obstacle(560, 175, 26),
                Obstacle(195, 415, 20, vx=38.0, vy=-26.0, moving=True),
                Obstacle(625, 290, 20, vx=-34.0, vy=30.0, moving=True),
            ]
            self.polygons = [
                PolygonObstacle(ensure_ccw([(285, 415), (365, 400), (380, 465), (300, 480)])),
                PolygonObstacle(ensure_ccw([(355, 155), (430, 145), (445, 205), (365, 215)])),
            ]
            init_poses = [
                (70, 80, 0.3),
                (730, 80, 2.8),
                (70, 520, -0.4),
                (730, 520, -2.7),
            ]
            self.robots = [
                DiffDriveRobot(i + 1, x, y, th, ROBOT_COLORS[i])
                for i, (x, y, th) in enumerate(init_poses)
            ]
            self.goals = []
            self._rebuild_cspace()
            for _ in range(3):
                self.add_random_goal()
            self._log("init: 4 robots | 2 C-space polygons | 7 beacons")

    def spot_clear(self, x: float, y: float, pad: float = 34.0) -> bool:
        for o in self.obstacles:
            if math.hypot(x - o.x, y - o.y) < o.r + pad:
                return False
        for poly in self.polygons:
            _, d, inside = closest_point_on_polygon_boundary((x, y), poly.vertices)
            if inside or d < pad:
                return False
        return True

    def add_random_goal(self) -> None:
        if self.scenario == "corridor":
            left_side = (self.next_gid % 2 == 0)
            x = random.uniform(75, 175) if left_side else random.uniform(625, 725)
            y = random.uniform(210, 390)
            self.goals.append(GoalNode(self.next_gid, x, y))
            self._log(f"task: spawned corridor goal G{self.next_gid}")
            self.next_gid += 1
            return

        for _ in range(40):
            x = random.uniform(55, ARENA_W - 55)
            y = random.uniform(55, ARENA_H - 55)
            if self.spot_clear(x, y, 30.0):
                self.goals.append(GoalNode(self.next_gid, x, y))
                self._log(f"task: spawned goal G{self.next_gid}")
                self.next_gid += 1
                return

    def add_moving_obs(self) -> None:
        for _ in range(30):
            x = random.uniform(140, ARENA_W - 140)
            y = random.uniform(140, ARENA_H - 140)
            if self.spot_clear(x, y, 28.0):
                vx = random.choice([-1, 1]) * random.uniform(30, 58)
                vy = random.choice([-1, 1]) * random.uniform(30, 58)
                self.obstacles.append(Obstacle(x, y, 20.0, vx=vx, vy=vy, moving=True))
                self._log("env: added moving obstacle")
                return

    def toggle_obstacle_at(self, x: float, y: float) -> None:
        for o in list(self.obstacles):
            if math.hypot(x - o.x, y - o.y) <= o.r + 6:
                self.obstacles.remove(o)
                self._log("env: removed obstacle")
                return
        if not self.spot_clear(x, y, 10.0):
            return
        self.obstacles.append(Obstacle(x, y, 26.0))
        self._log(f"env: added obstacle at ({int(x)},{int(y)})")

    def add_goal_at(self, x: float, y: float) -> None:
        if not self.spot_clear(x, y, 15.0):
            self._log("warn: goal overlaps an obstacle")
            return
        self.goals.append(GoalNode(self.next_gid, x, y))
        self._log(f"task: goal G{self.next_gid} at ({int(x)},{int(y)})")
        self.next_gid += 1

    def _step_comms(self) -> None:
        """Simulate peer-to-peer mesh state/covariance exchange, map merging, and auctions."""
        self.links.clear()
        for r in self.robots:
            r.peers.clear()

        for i in range(len(self.robots)):
            for j in range(i + 1, len(self.robots)):
                ra, rb = self.robots[i], self.robots[j]
                if np.linalg.norm(ra.true_pose[:2] - rb.true_pose[:2]) <= COMM_RADIUS:
                    if random.random() < PACKET_DROP_PROB:
                        self.pkts_drop += 1
                        continue
                    ra.peers[rb.rid] = (rb.est_pose[:2].copy(), rb.est_velocity_vec(), rb.P[:2, :2].copy())
                    rb.peers[ra.rid] = (ra.est_pose[:2].copy(), ra.est_velocity_vec(), ra.P[:2, :2].copy())
                    self.pkts_ok += 2
                    ltype = "STATE"

                    if self.tick_idx % 8 == 0:
                        ga = ra.merge_peer_map(rb.occ_grid)
                        gb = rb.merge_peer_map(ra.occ_grid)
                        if ga + gb > 5:
                            self.map_syncs += 1
                            ltype = "MAP"
                            self._log(f"mesh R{ra.rid}<->R{rb.rid}: map sync (+{ga}/+{gb})")
                    self.links.append((ra.rid, rb.rid, ltype))

        for g in self.goals:
            if g.reached or g.owner is not None:
                continue
            idle = [r for r in self.robots if r.goal_id is None]
            if not idle:
                continue
            winner = min(idle, key=lambda r: r.bid_for_goal(g))
            win_cost = winner.bid_for_goal(g)
            winner.goal_id = g.gid
            g.owner = winner.rid
            winner.waypoints.clear()
            self.pkts_ok += len(idle)
            self._log(f"auction: G{g.gid} -> R{winner.rid} (cost={win_cost:.0f})")

    def step(
        self,
        ctrl_mode: str = "CBF-HPI",
        unc_mode: str = "directional",
        noisy: bool = True,
        compute_bvc: bool = False,
    ) -> None:
        self.tick_idx += 1

        for o in self.obstacles:
            if o.moving:
                o.x += o.vx * DT
                o.y += o.vy * DT
                if o.x < o.r + 6 or o.x > ARENA_W - o.r - 6:
                    o.vx *= -1
                    o.x = float(np.clip(o.x, o.r + 6, ARENA_W - o.r - 6))
                if o.y < o.r + 6 or o.y > ARENA_H - o.r - 6:
                    o.vy *= -1
                    o.y = float(np.clip(o.y, o.r + 6, ARENA_H - o.r - 6))
                for poly in self.polygons:
                    cpt, d, inside = closest_point_on_polygon_boundary((o.x, o.y), poly.vertices)
                    if inside or d < o.r + 2.0:
                        nx = (o.x - cpt[0]) / (d + 1e-6)
                        ny = (o.y - cpt[1]) / (d + 1e-6)
                        if inside:
                            nx, ny = -nx, -ny
                        dot = o.vx * nx + o.vy * ny
                        if dot < 0.0:
                            o.vx -= 2.0 * dot * nx
                            o.vy -= 2.0 * dot * ny
                        o.x = cpt[0] + nx * (o.r + 3.0)
                        o.y = cpt[1] + ny * (o.r + 3.0)

        for r in self.robots:
            r.sense_lidar(self.obstacles, self.polygons, noisy=noisy)
            r.ekf_update_landmarks(self.landmarks, noisy=noisy)

        self._step_comms()

        gmap = {g.gid: g for g in self.goals if not g.reached}
        for r in self.robots:
            g = gmap.get(r.goal_id) if r.goal_id is not None else None
            r.compute_and_step(
                g,
                self.obstacles,
                self.polygons,
                ctrl_mode=ctrl_mode,
                unc_mode=unc_mode,
                noisy=noisy,
                compute_bvc=compute_bvc,
            )

            if g is not None and math.hypot(r.true_pose[0] - g.x, r.true_pose[1] - g.y) < ROBOT_R + 14.0:
                g.reached = True
                r.goal_id = None
                r.waypoints.clear()
                self.goals_done += 1
                self._log(f"done: R{r.rid} reached G{g.gid}")
                self.add_random_goal()

        self.goals = [g for g in self.goals if not g.reached]

        # Robot vs circular obstacle collision resolution
        for r in self.robots:
            for o in self.obstacles:
                d = math.hypot(r.true_pose[0] - o.x, r.true_pose[1] - o.y)
                if d < ROBOT_R + o.r - 1.5:
                    self.collisions += 1
                    nx = (r.true_pose[0] - o.x) / (d + 1e-6)
                    ny = (r.true_pose[1] - o.y) / (d + 1e-6)
                    r.true_pose[0] = o.x + nx * (ROBOT_R + o.r + 1.5)
                    r.true_pose[1] = o.y + ny * (ROBOT_R + o.r + 1.5)
                    r.v *= -0.2

            # Robot vs convex polygon collision resolution
            for poly in self.polygons:
                cpt, d, inside = closest_point_on_polygon_boundary(
                    (float(r.true_pose[0]), float(r.true_pose[1])), poly.vertices
                )
                if inside or d < ROBOT_R - 1.5:
                    self.collisions += 1
                    nx = (r.true_pose[0] - cpt[0]) / (d + 1e-6)
                    ny = (r.true_pose[1] - cpt[1]) / (d + 1e-6)
                    if inside:
                        nx, ny = -nx, -ny
                    r.true_pose[0] = cpt[0] + nx * (ROBOT_R + 1.5)
                    r.true_pose[1] = cpt[1] + ny * (ROBOT_R + 1.5)
                    r.v *= -0.2

        # Inter-robot collision resolution
        for i in range(len(self.robots)):
            for j in range(i + 1, len(self.robots)):
                ra, rb = self.robots[i], self.robots[j]
                dx = ra.true_pose[0] - rb.true_pose[0]
                dy = ra.true_pose[1] - rb.true_pose[1]
                d = math.hypot(dx, dy)
                if d < 2.0 * ROBOT_R - 1.0:
                    self.collisions += 1
                    nx, ny = dx / (d + 1e-6), dy / (d + 1e-6)
                    overlap = (2.0 * ROBOT_R - d) * 0.5 + 0.5
                    ra.true_pose[0] += nx * overlap
                    ra.true_pose[1] += ny * overlap
                    rb.true_pose[0] -= nx * overlap
                    rb.true_pose[1] -= ny * overlap

        if self.tick_idx % 5 == 0:
            stats = self.get_stats()
            self.metrics_history.append((
                self.tick_idx,
                self.scenario,
                ctrl_mode,
                unc_mode,
                round(stats["mapped_pct"], 2),
                self.goals_done,
                self.collisions,
                round(stats["mean_ekf_err"], 2),
                round(stats["total_energy"], 2),
                stats["safety_triggers"],
            ))

    def get_fused_map(self) -> Tuple[np.ndarray, np.ndarray, float]:
        stack = np.stack([r.occ_grid for r in self.robots], axis=0)
        fused_max = np.max(stack, axis=0)
        known = np.max(np.abs(stack), axis=0) > 0.35
        mapped_pct = 100.0 * float(np.mean(known))
        return fused_max, known, mapped_pct

    def get_stats(self) -> Dict[str, float]:
        _, _, mapped_pct = self.get_fused_map()
        mean_ekf = sum(r.pos_err for r in self.robots) / len(self.robots)
        if self.metrics_history:
            avg_ekf = sum(row[7] for row in self.metrics_history) / len(self.metrics_history)
        else:
            avg_ekf = mean_ekf
        tot_energy = sum(r.energy for r in self.robots)
        tot_safe = sum(r.safety_count for r in self.robots)
        min_clear = min(r.min_clear_seen for r in self.robots)
        drop_pct = 100.0 * self.pkts_drop / max(1, self.pkts_ok + self.pkts_drop)
        return {
            "mapped_pct": mapped_pct,
            "goals_done": self.goals_done,
            "collisions": self.collisions,
            "mean_ekf_err": mean_ekf,
            "avg_ekf_err": avg_ekf,
            "total_energy": tot_energy,
            "safety_triggers": tot_safe,
            "min_clearance": min_clear,
            "drop_pct": drop_pct,
            "pkts_ok": self.pkts_ok,
            "map_syncs": self.map_syncs,
        }

    def export_csv(self, ctrl_mode: str, unc_mode: str) -> str:
        fname = f"sim_run_{self.scenario}_{ctrl_mode.lower()}_{unc_mode}_{int(time.time())}.csv"
        with open(fname, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "step", "scenario", "controller", "uncertainty", "mapped_pct",
                "goals_done", "collisions", "mean_ekf_err_px", "total_energy", "safety_triggers",
            ])
            writer.writerows(self.metrics_history)
        self._log(f"io: saved {fname}")
        return fname