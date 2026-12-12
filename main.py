import json
import math
import socket
import tkinter as tk

from config import ARENA_H, ARENA_W, CELL_PX, GRID_COLS, GRID_ROWS, ROBOT_R
from geometry import covariance_ellipse_points
from world import SimulationWorld


class SwarmSimUI:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Multi-Robot Swarm Navigation & Computational Geometry Simulator")
        self.root.configure(bg="#181a1f")
        self.root.resizable(False, False)

        self.running = True
        self.scenario = tk.StringVar(value="swarm")
        self.ctrl_mode = tk.StringVar(value="CBF-HPI")
        self.unc_mode = tk.StringVar(value="directional")

        self.var_noise = tk.BooleanVar(value=True)
        self.var_ekf = tk.BooleanVar(value=True)
        self.var_bvc = tk.BooleanVar(value=True)
        self.var_cspace = tk.BooleanVar(value=True)
        self.var_lidar = tk.BooleanVar(value=True)
        self.var_map = tk.BooleanVar(value=True)
        self.var_comms = tk.BooleanVar(value=True)
        self.var_udp = tk.BooleanVar(value=False)

        self.udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.udp_sock.setblocking(False)

        self.world = SimulationWorld(scenario="swarm")
        self._build_layout()
        self._loop()

    def _build_layout(self) -> None:
        container = tk.Frame(self.root, bg="#181a1f")
        container.pack(padx=10, pady=10)

        left = tk.Frame(container, bg="#181a1f")
        left.pack(side=tk.LEFT)

        tk.Label(
            left,
            text="Left-click: toggle obstacle  |  Right-click: spawn goal",
            bg="#181a1f", fg="#a0a8b4", font=("Segoe UI", 9),
        ).pack(anchor="w", pady=(0, 5))

        self.canvas = tk.Canvas(
            left, width=ARENA_W, height=ARENA_H, bg="#12151c",
            highlightthickness=1, highlightbackground="#3a3f4b",
        )
        self.canvas.pack()
        self.canvas.bind("<Button-1>", self._on_left_click)
        self.canvas.bind("<Button-3>", self._on_right_click)

        right = tk.Frame(container, bg="#21252b", width=340, padx=12, pady=10)
        right.pack(side=tk.RIGHT, fill=tk.Y, padx=(10, 0))
        right.pack_propagate(False)

        tk.Label(right, text="SIMULATION CONTROLS", bg="#21252b", fg="#e6e6e6", font=("Segoe UI", 9, "bold")).pack(anchor="w")

        bgrid = tk.Frame(right, bg="#21252b")
        bgrid.pack(fill=tk.X, pady=(4, 6))
        self.btn_pause = tk.Button(bgrid, text="Pause", command=self._toggle_pause, bg="#2c313a", fg="white", relief=tk.FLAT, pady=3)
        self.btn_pause.grid(row=0, column=0, sticky="ew", padx=2, pady=2)
        tk.Button(bgrid, text="Reset", command=self._reset, bg="#2c313a", fg="white", relief=tk.FLAT, pady=3).grid(row=0, column=1, sticky="ew", padx=2, pady=2)
        tk.Button(bgrid, text="+ Goal", command=self.world.add_random_goal, bg="#235c3a", fg="white", relief=tk.FLAT, pady=3).grid(row=1, column=0, sticky="ew", padx=2, pady=2)
        tk.Button(bgrid, text="+ Moving Obs", command=self.world.add_moving_obs, bg="#7a3b1e", fg="white", relief=tk.FLAT, pady=3).grid(row=1, column=1, sticky="ew", padx=2, pady=2)
        tk.Button(bgrid, text="Export CSV Metrics", command=self._export_csv, bg="#28559a", fg="white", relief=tk.FLAT, pady=3).grid(row=2, column=0, columnspan=2, sticky="ew", padx=2, pady=2)
        bgrid.columnconfigure(0, weight=1)
        bgrid.columnconfigure(1, weight=1)

        tk.Label(right, text="SCENARIO & UNCERTAINTY MODEL", bg="#21252b", fg="deepskyblue", font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(3, 1))
        scen_row = tk.Frame(right, bg="#21252b")
        scen_row.pack(fill=tk.X)
        for text, val in [("Swarm Arena", "swarm"), ("Narrow Corridor", "corridor")]:
            tk.Radiobutton(
                scen_row, text=text, variable=self.scenario, value=val, command=self._reset,
                bg="#21252b", fg="#e6e6e6", selectcolor="#12151c",
                activebackground="#21252b", activeforeground="white", font=("Segoe UI", 8),
            ).pack(side=tk.LEFT, expand=True)

        unc_row = tk.Frame(right, bg="#21252b")
        unc_row.pack(fill=tk.X, pady=(0, 4))
        for text, val in [("Directional σ_n", "directional"), ("Isotropic √tr(P)", "isotropic")]:
            tk.Radiobutton(
                unc_row, text=text, variable=self.unc_mode, value=val,
                bg="#21252b", fg="#e6e6e6", selectcolor="#12151c",
                activebackground="#21252b", activeforeground="white", font=("Segoe UI", 8),
            ).pack(side=tk.LEFT, expand=True)

        tk.Label(right, text="AVOIDANCE CONTROLLER", bg="#21252b", fg="deepskyblue", font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(2, 1))
        rad_row = tk.Frame(right, bg="#21252b")
        rad_row.pack(fill=tk.X, pady=(0, 4))
        for text, val in [("CBF-HPI", "CBF-HPI"), ("U-BVC", "U-BVC"), ("APF", "APF")]:
            tk.Radiobutton(
                rad_row, text=text, variable=self.ctrl_mode, value=val,
                bg="#21252b", fg="#e6e6e6", selectcolor="#12151c",
                activebackground="#21252b", activeforeground="white", font=("Segoe UI", 8),
            ).pack(side=tk.LEFT, expand=True)

        tk.Label(right, text="SENSOR & GEOMETRY LAYERS", bg="#21252b", fg="deepskyblue", font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(2, 2))
        lgrid = tk.Frame(right, bg="#21252b")
        lgrid.pack(fill=tk.X)
        options = [
            ("Noise + EKF", self.var_noise),
            ("EKF 2σ Ellipses", self.var_ekf),
            ("Voronoi (U-BVC)", self.var_bvc),
            ("Minkowski C-Space", self.var_cspace),
            ("360° LiDAR", self.var_lidar),
            ("Occupancy Grid", self.var_map),
            ("Mesh Links", self.var_comms),
            ("UDP :5005 (ROS2)", self.var_udp),
        ]
        for idx, (label, var) in enumerate(options):
            tk.Checkbutton(
                lgrid, text=label, variable=var, bg="#21252b", fg="#cccccc",
                selectcolor="#12151c", activebackground="#21252b", activeforeground="white",
                font=("Segoe UI", 8), anchor="w",
            ).grid(row=idx // 2, column=idx % 2, sticky="w", padx=1)

        tk.Label(right, text="LIVE METRICS", bg="#21252b", fg="deepskyblue", font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(6, 2))
        self.lbl_stats = tk.Label(
            right, text="", bg="#16191f", fg="#e6e6e6", justify=tk.LEFT,
            font=("Consolas", 8), padx=8, pady=5, anchor="w",
        )
        self.lbl_stats.pack(fill=tk.X)

        tk.Label(right, text="MESH NETWORK LOG", bg="#21252b", fg="mediumpurple", font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(6, 2))
        self.txt_log = tk.Text(
            right, height=8, bg="#101216", fg="lightskyblue", font=("Consolas", 8),
            relief=tk.FLAT, state=tk.DISABLED, wrap=tk.WORD,
        )
        self.txt_log.pack(fill=tk.BOTH, expand=True)

    def _toggle_pause(self) -> None:
        self.running = not self.running
        self.btn_pause.configure(text="Resume" if not self.running else "Pause")

    def _reset(self) -> None:
        self.world.reset(scenario=self.scenario.get())

    def _export_csv(self) -> None:
        self.world.export_csv(self.ctrl_mode.get(), self.unc_mode.get())

    def _on_left_click(self, ev) -> None:
        self.world.toggle_obstacle_at(float(ev.x), float(ev.y))

    def _on_right_click(self, ev) -> None:
        self.world.add_goal_at(float(ev.x), float(ev.y))

    def _send_udp(self) -> None:
        if not self.var_udp.get():
            return
        msg = {
            "step": self.world.tick_idx,
            "scenario": self.scenario.get(),
            "mode": self.ctrl_mode.get(),
            "unc_mode": self.unc_mode.get(),
            "robots": [
                {
                    "id": r.rid,
                    "true": [round(float(x), 2) for x in r.true_pose],
                    "est": [round(float(x), 2) for x in r.est_pose],
                    "cov_xy": [round(float(v), 3) for v in r.P[:2, :2].flatten()],
                    "v": round(r.v, 2),
                    "w": round(r.w, 3),
                    "bvc": [[round(float(x), 1), round(float(y), 1)] for x, y in r.bvc_cell],
                }
                for r in self.world.robots
            ],
            "polygons": [
                [[round(float(x), 1), round(float(y), 1)] for x, y in p.vertices]
                for p in self.world.polygons
            ],
        }
        try:
            self.udp_sock.sendto(json.dumps(msg).encode("utf-8"), ("127.0.0.1", 5005))
        except Exception:
            pass

    def _draw(self) -> None:
        c = self.canvas
        c.delete("all")

        fused_max, known, _ = self.world.get_fused_map()

        if self.var_map.get():
            for gy in range(GRID_ROWS):
                for gx in range(GRID_COLS):
                    x0, y0 = gx * CELL_PX, gy * CELL_PX
                    if fused_max[gy, gx] > 0.65:
                        c.create_rectangle(x0, y0, x0 + CELL_PX, y0 + CELL_PX, fill="#551a1a", outline="#772222")
                    elif known[gy, gx]:
                        c.create_rectangle(x0, y0, x0 + CELL_PX, y0 + CELL_PX, fill="#1a2639", outline="#223047")

        if self.var_bvc.get():
            for r in self.world.robots:
                if len(r.bvc_cell) >= 3:
                    flat = [v for pt in r.bvc_cell for v in pt]
                    c.create_polygon(*flat, fill="", outline=r.color, dash=(3, 4), width=1)

        if self.var_cspace.get():
            for cpoly in self.world.cspace_polygons:
                if len(cpoly) >= 3:
                    flat = [v for pt in cpoly for v in pt]
                    c.create_polygon(*flat, fill="", outline="#d19a66", dash=(4, 3), width=1)

        for poly in self.world.polygons:
            flat = [v for pt in poly.vertices for v in pt]
            c.create_polygon(*flat, fill="#2e3440", outline="#81a1c1", width=2)

        for lm in self.world.landmarks:
            s = 6
            c.create_polygon(lm.x, lm.y - s, lm.x - s, lm.y + s, lm.x + s, lm.y + s, fill="gold", outline="lightyellow")

        for o in self.world.obstacles:
            fill = "#8c3818" if o.moving else "#3b4252"
            out = "coral" if o.moving else "#687387"
            c.create_oval(o.x - o.r, o.y - o.r, o.x + o.r, o.y + o.r, fill=fill, outline=out, width=2)
            if o.moving:
                c.create_line(o.x, o.y, o.x + o.vx * 0.4, o.y + o.vy * 0.4, fill="peachpuff", arrow=tk.LAST, width=2)

        for g in self.world.goals:
            c.create_oval(g.x - 11, g.y - 11, g.x + 11, g.y + 11, outline="mediumseagreen", width=2)
            c.create_oval(g.x - 4, g.y - 4, g.x + 4, g.y + 4, fill="lightgreen", outline="")
            tag = f"G{g.gid} (R{g.owner})" if g.owner else f"G{g.gid}"
            c.create_text(g.x, g.y - 18, text=tag, fill="palegreen", font=("Consolas", 8))

        if self.var_comms.get():
            rmap = {r.rid: r for r in self.world.robots}
            for ia, ib, lt in self.world.links:
                ra, rb = rmap[ia], rmap[ib]
                col = "hotpink" if lt == "MAP" else "cyan"
                c.create_line(
                    ra.true_pose[0], ra.true_pose[1], rb.true_pose[0], rb.true_pose[1],
                    fill=col, dash=(4, 4), width=2 if lt == "MAP" else 1,
                )

        for r in self.world.robots:
            tx, ty, tth = r.true_pose
            ex, ey, _ = r.est_pose

            if len(r.trail) > 2:
                c.create_line(*[v for p in r.trail for v in p], fill="#3a404d", width=2)

            if r.waypoints:
                pts = [(ex, ey)] + r.waypoints
                c.create_line(*[v for p in pts for v in p], fill=r.color, dash=(3, 5), width=1)

            if self.var_lidar.get():
                for hx, hy, hit in r.lidar_vis[::2]:
                    c.create_line(tx, ty, hx, hy, fill="crimson" if hit else "#223b5e", width=1)

            if self.var_ekf.get():
                ell_pts = covariance_ellipse_points(float(ex), float(ey), r.P[:2, :2], n_sigma=2.0)
                c.create_polygon(*[v for p in ell_pts for v in p], fill="", outline="yellow", dash=(2, 2), width=1)
                c.create_line(tx, ty, ex, ey, fill="yellow", width=1)
                c.create_oval(ex - 3, ey - 3, ex + 3, ey + 3, outline="yellow")

            if r.safety_triggered:
                c.create_oval(tx - ROBOT_R - 6, ty - ROBOT_R - 6, tx + ROBOT_R + 6, ty + ROBOT_R + 6, outline="orange", width=2)

            c.create_oval(tx - ROBOT_R, ty - ROBOT_R, tx + ROBOT_R, ty + ROBOT_R, fill=r.color, outline="white", width=2)
            c.create_line(tx, ty, tx + math.cos(tth) * (ROBOT_R + 5), ty + math.sin(tth) * (ROBOT_R + 5), fill="white", width=2)
            c.create_text(tx, ty, text=f"R{r.rid}", fill="#111111", font=("Segoe UI", 8, "bold"))

        s = self.world.get_stats()
        self.lbl_stats.configure(
            text=(
                f"Map Coverage   : {s['mapped_pct']:5.1f} %\n"
                f"Goals Reached  : {int(s['goals_done'])}\n"
                f"Mean EKF Error : {s['mean_ekf_err']:5.2f} px\n"
                f"Control Energy : {s['total_energy']:6.1f}\n"
                f"Safety Filter  : {int(s['safety_triggers'])}\n"
                f"Collisions     : {int(s['collisions'])}\n"
                f"Mesh OK / Drop : {int(s['pkts_ok'])} ({s['drop_pct']:4.1f}%)\n"
                f"Map Syncs      : {int(s['map_syncs'])}"
            )
        )

        self.txt_log.configure(state=tk.NORMAL)
        self.txt_log.delete("1.0", tk.END)
        self.txt_log.insert(tk.END, "\n".join(self.world.logs[-9:]))
        self.txt_log.see(tk.END)
        self.txt_log.configure(state=tk.DISABLED)

    def _loop(self) -> None:
        if self.running:
            self.world.step(
                ctrl_mode=self.ctrl_mode.get(),
                unc_mode=self.unc_mode.get(),
                noisy=self.var_noise.get(),
                compute_bvc=self.var_bvc.get() or self.var_udp.get(),
            )
            self._send_udp()
        self._draw()
        self.root.after(33, self._loop)


if __name__ == "__main__":
    app_root = tk.Tk()
    SwarmSimUI(app_root)
    app_root.mainloop()