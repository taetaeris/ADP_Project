import itertools
import math
import numpy as np
from scipy.interpolate import PchipInterpolator
from typing import List, Tuple, Optional, Any


class QuinticPolynomial:
    """5th-order polynomial for lateral trajectory d(t) with zero end velocity/accel."""

    def __init__(self, xs: float, vxs: float, axs: float, xe: float, vxe: float, axe: float, T: float):
        self.a0 = xs
        self.a1 = vxs
        self.a2 = 0.5 * axs

        T2 = T * T
        T3 = T2 * T
        T4 = T3 * T
        T5 = T4 * T

        A = np.array([
            [T3, T4, T5],
            [3.0 * T2, 4.0 * T3, 5.0 * T4],
            [6.0 * T, 12.0 * T2, 20.0 * T3],
        ])
        b = np.array([
            xe - self.a0 - self.a1 * T - self.a2 * T2,
            vxe - self.a1 - 2.0 * self.a2 * T,
            axe - 2.0 * self.a2,
        ])
        x = np.linalg.solve(A, b)
        self.a3, self.a4, self.a5 = x[0], x[1], x[2]

    def calc_point(self, t: np.ndarray) -> np.ndarray:
        return self.a0 + self.a1 * t + self.a2 * t**2 + self.a3 * t**3 + self.a4 * t**4 + self.a5 * t**5

    def calc_first_derivative(self, t: np.ndarray) -> np.ndarray:
        return self.a1 + 2.0 * self.a2 * t + 3.0 * self.a3 * t**2 + 4.0 * self.a4 * t**3 + 5.0 * self.a5 * t**4

    def calc_second_derivative(self, t: np.ndarray) -> np.ndarray:
        return 2.0 * self.a2 + 6.0 * self.a3 * t + 12.0 * self.a4 * t**2 + 20.0 * self.a5 * t**3

    def calc_third_derivative(self, t: np.ndarray) -> np.ndarray:
        return 6.0 * self.a3 + 24.0 * self.a4 * t + 60.0 * self.a5 * t**2


class QuarticPolynomial:
    """4th-order polynomial for longitudinal trajectory s(t) with target end velocity."""

    def __init__(self, xs: float, vxs: float, axs: float, vxe: float, axe: float, T: float):
        self.a0 = xs
        self.a1 = vxs
        self.a2 = 0.5 * axs

        T2 = T * T
        T3 = T2 * T

        A = np.array([
            [3.0 * T2, 4.0 * T3],
            [6.0 * T, 12.0 * T2],
        ])
        b = np.array([
            vxe - self.a1 - 2.0 * self.a2 * T,
            axe - 2.0 * self.a2,
        ])
        x = np.linalg.solve(A, b)
        self.a3, self.a4 = x[0], x[1]

    def calc_point(self, t: np.ndarray) -> np.ndarray:
        return self.a0 + self.a1 * t + self.a2 * t**2 + self.a3 * t**3 + self.a4 * t**4

    def calc_first_derivative(self, t: np.ndarray) -> np.ndarray:
        return self.a1 + 2.0 * self.a2 * t + 3.0 * self.a3 * t**2 + 4.0 * self.a4 * t**3

    def calc_second_derivative(self, t: np.ndarray) -> np.ndarray:
        return 2.0 * self.a2 + 6.0 * self.a3 * t + 12.0 * self.a4 * t**2

    def calc_third_derivative(self, t: np.ndarray) -> np.ndarray:
        return 6.0 * self.a3 + 24.0 * self.a4 * t


class FrenetTrajectoryPlanner:
    """
    Frenet-frame multi-objective trajectory planner based on:
    - Huang et al., "Trajectory Planning in Frenet Frame via Multi-Objective Optimization" (IEEE Access 2023)
    - Team 5 multi-obstacle horizon & consistency extensions.
    """

    def __init__(
        self,
        car_width: float = 0.31,
        wall_margin: float = 0.16,
        obs_margin: float = 0.15,
        kappa_max: float = 1.55,
        a_lat_max: float = 4.8,
        horizon_dist: float = 8.5,
        dt: float = 0.08,
    ):
        self.car_width = car_width
        self.wall_margin = wall_margin
        self.obs_margin = obs_margin
        self.kappa_max = kappa_max
        self.a_lat_max = a_lat_max
        self.horizon_dist = horizon_dist
        self.dt = dt

        # Sampling parameters (speed-adaptive in plan())
        self.t_samples = [0.65, 0.95, 1.35]
        self.t_samples_fast = [0.45, 0.70, 1.05]
        self.v_scales = [1.0, 0.72, 0.45]

        # Cost weights (with expected traversal time C_time for high-speed time-optimal avoidance)
        self.k_j = 0.05
        self.k_t = 0.10
        self.k_d = 1.60
        self.k_lat = 1.0
        self.k_lon = 0.40
        self.w_o = 2.20
        self.w_c = 2.40
        self.w_time = 0.80

        self.prev_d_T: float = 0.0

    def plan(
        self,
        cur_s: float,
        cur_d: float,
        cur_vs: float,
        gb_wpnts: List[Any],
        gb_max_s: float,
        gb_max_idx: int,
        obstacles: List[Any],
        converter: Any,
        cur_d_dot: float = 0.0,
        cur_d_ddot: float = 0.0,
    ) -> Optional[dict]:
        """Generate, filter, and score candidate Frenet trajectories; return best trajectory dict."""
        wpnt_dist = gb_wpnts[1].s_m - gb_wpnts[0].s_m
        cur_idx = int((cur_s / wpnt_dist) % gb_max_idx)
        v_ref = max(1.5, float(gb_wpnts[cur_idx].vx_mps))
        v_start = max(1.0, float(cur_vs))

        # Sample lateral target offsets d_T within local track bounds around horizon
        look_idxs = [int(((cur_s + ds) / wpnt_dist) % gb_max_idx) for ds in np.linspace(0.5, self.horizon_dist, 12)]
        max_left = max(gb_wpnts[i].d_left for i in look_idxs)
        max_right = max(gb_wpnts[i].d_right for i in look_idxs)

        # Pre-extract obstacle arrays in local frame ahead of cur_s
        obs_list = []
        for obs in obstacles:
            ds_center = ((obs.s_center - cur_s + 0.5) % gb_max_s) - 0.5
            if -0.5 <= ds_center <= self.horizon_dist + 2.5:
                obs_len = max(0.30, abs(obs.s_end - obs.s_start))
                obs_wid = max(0.30, abs(obs.d_left - obs.d_right))
                r_obs = 0.5 * np.hypot(obs_len, obs_wid)
                obs_list.append((
                    ds_center,
                    float(obs.d_center),
                    float(obs.d_left),
                    float(obs.d_right),
                    float(obs.vs),
                    float(obs.vd),
                    0.5 * obs_len,
                    0.5 * obs_wid,
                    r_obs,
                ))
        obs_list.sort(key=lambda o: o[0])
        ahead_obs = [o for o in obs_list if o[0] > 0.1]
        min_ds_obs = ahead_obs[0][0] if ahead_obs else 99.0
        max_ds_obs = ahead_obs[-1][0] if ahead_obs else 0.0
        n_obs = len(obs_list)

        best_cand = None
        best_cost = float("inf")

        # Pass 1: nominal safety margins (fast, 40Hz-capable)
        # Pass 2: relaxed margins, higher kappa cap, slower speeds, obstacle-aligned T
        margin_passes = [
            (self.wall_margin, self.obs_margin, self.kappa_max, 15, (0.0,), self.v_scales, 0.70, [0.0, -0.35, 0.35, -0.60, 0.60]),
            (0.04, 0.05, 2.45, 13, (0.0,), [0.55, 0.35], 0.55, [0.0, -0.45, 0.45, -0.75, 0.75]),
        ]

        for p_idx, (wall_m, obs_m, k_limit, n_d, t_holds, v_scale_list, t_ret, d_end_base) in enumerate(margin_passes):
            half_car_m = 0.5 * self.car_width + wall_m
            d_min = -max(0.1, max_right - half_car_m)
            d_max = max(0.1, max_left - half_car_m)
            d_samples = np.unique(np.round(np.concatenate([
                np.linspace(max(d_min, -1.4), min(d_max, 1.4), n_d),
                np.array([0.0])
            ]), 3))

            if n_obs >= 2:
                d_end_list = [d for d in d_end_base if d_min - 0.05 <= d <= d_max + 0.05]
                if 0.0 not in d_end_list:
                    d_end_list.insert(0, 0.0)
            else:
                d_end_list = [0.0]

            base_t = list(self.t_samples_fast if (cur_vs >= 3.2 or p_idx > 0) else self.t_samples)

            for v_scale in v_scale_list:
                v_T = max(1.0, v_ref * v_scale)
                v_avg = 0.5 * (v_start + v_T)
                active_t_samples = list(base_t)
                if p_idx > 0 and ahead_obs:
                    t_obs1 = float(np.clip(ahead_obs[0][0] / max(v_avg, 0.8), 0.35, 2.2))
                    if all(abs(t_obs1 - t0) > 0.15 for t0 in active_t_samples):
                        active_t_samples.append(round(t_obs1, 2))

                for T in active_t_samples:
                    t_plan = np.arange(0.0, T + 1e-6, self.dt)
                    lon_poly = QuarticPolynomial(0.0, v_start, 0.0, v_T, 0.0, T)
                    s_plan = lon_poly.calc_point(t_plan)
                    v_plan = np.maximum(0.8, lon_poly.calc_first_derivative(t_plan))
                    j_s = lon_poly.calc_third_derivative(t_plan)

                    # Extend horizon at constant v_T if s_plan[-1] < horizon_dist
                    if s_plan[-1] < self.horizon_dist:
                        t_ext_needed = (self.horizon_dist - s_plan[-1]) / v_T
                        n_ext = int(np.ceil(t_ext_needed / self.dt))
                        t_ext = T + np.arange(1, n_ext + 1) * self.dt
                        s_ext = s_plan[-1] + v_T * (t_ext - T)
                        v_ext = np.full_like(t_ext, v_T)
                        t_full = np.concatenate([t_plan, t_ext])
                        s_rel = np.concatenate([s_plan, s_ext])
                        v_full = np.concatenate([v_plan, v_ext])
                    else:
                        t_full = t_plan
                        s_rel = s_plan
                        v_full = v_plan

                    s_abs = (cur_s + s_rel) % gb_max_s
                    gb_idxs = (s_abs / wpnt_dist).astype(int) % gb_max_idx
                    gb_vx = np.array([gb_wpnts[idx].vx_mps for idx in gb_idxs])
                    tb_left = np.array([gb_wpnts[idx].d_left for idx in gb_idxs])
                    tb_right = np.array([gb_wpnts[idx].d_right for idx in gb_idxs])
                    upper_d = tb_left - half_car_m
                    lower_d = -tb_right + half_car_m

                    for d_T in d_samples:
                        # Generate 1-phase hold and (when evading) 2-phase avoid-and-return profiles
                        lat_profiles = []
                        lat_poly = QuinticPolynomial(cur_d, cur_d_dot, cur_d_ddot, d_T, 0.0, 0.0, T)
                        d_plan = lat_poly.calc_point(t_plan)
                        j_d = lat_poly.calc_third_derivative(t_plan)
                        if len(t_full) > len(t_plan):
                            d_hold = np.concatenate([d_plan, np.full(len(t_full) - len(t_plan), d_T)])
                        else:
                            d_hold = d_plan
                        lat_profiles.append((d_hold, j_d))

                        if abs(d_T) > 0.05 and len(t_full) > len(t_plan):
                            for d_end in d_end_list:
                                if abs(d_end - d_T) < 0.05:
                                    continue
                                for T_hold in t_holds:
                                    t_ret_start = T + T_hold
                                    mask_1 = t_full <= T
                                    mask_h = (t_full > T) & (t_full <= t_ret_start)
                                    mask_2 = (t_full > t_ret_start) & (t_full <= t_ret_start + t_ret)
                                    t1 = t_full[mask_1]
                                    t2 = t_full[mask_2] - t_ret_start
                                    n_hold = int(np.sum(mask_h))
                                    n_after = len(t_full) - len(t1) - n_hold - len(t2)
                                    if n_after < 0 or len(t2) == 0:
                                        continue
                                    p2 = QuinticPolynomial(d_T, 0.0, 0.0, d_end, 0.0, 0.0, t_ret)
                                    d_ret = np.concatenate([
                                        lat_poly.calc_point(t1),
                                        np.full(n_hold, d_T),
                                        p2.calc_point(t2),
                                        np.full(n_after, d_end),
                                    ])
                                    j_ret = np.concatenate([
                                        lat_poly.calc_third_derivative(t1),
                                        np.zeros(n_hold),
                                        p2.calc_third_derivative(t2),
                                        np.zeros(n_after),
                                    ])
                                    lat_profiles.append((d_ret, j_ret))

                        for (d_full, j_d_prof) in lat_profiles:
                            # Stage 1: Track Bounds Check (cheapest, vectorized)
                            if np.any(d_full > upper_d) or np.any(d_full < lower_d):
                                continue

                            # Stage 2: Multi-Obstacle Elliptical Collision Check in (s, d) with temporal propagation
                            collided = False
                            min_clearances = []
                            for (ds0, dc0, dl0, dr0, ovs, ovd, hlen, hwid, r_obs) in obs_list:
                                obs_s_t = ds0 + ovs * t_full
                                obs_d_t = dc0 + ovd * t_full
                                ds_diff = np.abs(s_rel - obs_s_t)
                                dd_diff = np.abs(d_full - obs_d_t)

                                safe_s = hlen + 0.5 * self.car_width + obs_m
                                safe_d = hwid + 0.5 * self.car_width + obs_m
                                if np.any((ds_diff / safe_s) ** 2 + (dd_diff / safe_d) ** 2 < 1.0):
                                    collided = True
                                    break

                                dist_center = np.hypot(ds_diff, dd_diff)
                                edge_clear = float(np.min(dist_center)) - r_obs - 0.5 * self.car_width
                                min_clearances.append(max(0.01, edge_clear))

                            if collided:
                                continue

                            # Stage 3: Cartesian Transform + Curvature & Lateral Accel Check
                            xy = converter.get_cartesian(s_abs, d_full)
                            x_arr, y_arr = xy[0], xy[1]
                            dx = np.gradient(x_arr)
                            dy = np.gradient(y_arr)
                            ds_cart = np.hypot(dx, dy)
                            ds_cart = np.maximum(ds_cart, 1e-4)
                            psi = np.arctan2(dy, dx)
                            dpsi = np.unwrap(psi)
                            kappa = np.gradient(dpsi) / ds_cart

                            max_k = float(np.max(np.abs(kappa)))
                            if max_k > k_limit:
                                continue

                            # Target speeds along path capped by lateral acceleration limit & global speed scaling
                            v_curve_cap = np.sqrt(self.a_lat_max / np.maximum(np.abs(kappa), 1e-3))
                            v_cmd = np.minimum(np.minimum(v_full, gb_vx * v_scale), v_curve_cap)

                            # Multi-obstacle / tight-clearance speed cap + backward braking feasibility
                            min_clear = min(min_clearances) if min_clearances else 9.9
                            if n_obs >= 2:
                                cap_v = 3.2 if (p_idx > 0 or min_clear < 0.28) else 3.8
                                in_zone = (s_rel >= max(0.0, min_ds_obs - 2.0)) & (s_rel <= max_ds_obs + 1.0)
                                v_cmd = np.where(in_zone, np.minimum(v_cmd, cap_v), v_cmd)
                            elif n_obs == 1 and (min_clear < 0.28 or abs(d_T - cur_d) > 0.45):
                                in_zone = (s_rel >= max(0.0, min_ds_obs - 1.2)) & (s_rel <= min_ds_obs + 0.8)
                                v_cmd = np.where(in_zone, np.minimum(v_cmd, 4.4), v_cmd)

                            for idx_v in range(len(v_cmd) - 2, -1, -1):
                                v_cmd[idx_v] = min(
                                    v_cmd[idx_v],
                                    math.sqrt(v_cmd[idx_v + 1] ** 2 + 2.0 * 3.0 * float(ds_cart[idx_v])),
                                )

                            # Multi-Objective Cost Function
                            c_jerk = float(np.sum(j_d_prof**2) * self.dt + np.sum(j_s**2) * self.dt) * 0.01
                            c_lat = self.k_j * c_jerk + self.k_t * T + self.k_d * (d_T ** 2)
                            c_lon = (v_ref - v_T) ** 2
                            c_safety = self.w_o * sum(np.exp(-2.5 * c) for c in min_clearances) if min_clearances else 0.0
                            c_consist = self.w_c * ((d_T - self.prev_d_T) ** 2)
                            if min_ds_obs < 3.5 and abs(self.prev_d_T) > 0.25 and (d_T * self.prev_d_T < 0.0):
                                c_consist += 12.0
                            c_time = self.w_time * float(np.sum(ds_cart / np.maximum(v_cmd, 0.5)))

                            total_cost = self.k_lat * c_lat + self.k_lon * c_lon + c_safety + c_consist + c_time

                            if total_cost < best_cost:
                                best_cost = total_cost
                                best_cand = {
                                    "s": s_abs,
                                    "d": d_full,
                                    "x": x_arr,
                                    "y": y_arr,
                                    "psi": psi,
                                    "kappa": kappa,
                                    "vx": v_cmd,
                                    "d_T": float(d_T),
                                    "T": float(T),
                                }
            if best_cand is not None:
                break

        if best_cand is not None:
            if min_ds_obs < 2.5 and abs(self.prev_d_T) > 0.25 and best_cand["d_T"] * self.prev_d_T < 0.0:
                cand3 = self._plan_chicane_fallback(
                    cur_s, cur_d, gb_wpnts, gb_max_s, gb_max_idx, obs_list, converter
                )
                if cand3 is not None and cand3["d_T"] * self.prev_d_T > 0.0:
                    best_cand = cand3
            self.prev_d_T = best_cand["d_T"]
            return self._resample_uniform(best_cand, gb_max_s)

        # Pass 3: ultra-fast obstacle-guided PCHIP chicane fallback when fixed-T quintics find no path
        best_cand = self._plan_chicane_fallback(
            cur_s, cur_d, gb_wpnts, gb_max_s, gb_max_idx, obs_list, converter
        )
        if best_cand is not None:
            self.prev_d_T = best_cand["d_T"]
            return self._resample_uniform(best_cand, gb_max_s)

        # No collision-free avoidance trajectory found: return None so state_machine enters TRAILING safely
        return None

    def _plan_chicane_fallback(
        self,
        cur_s: float,
        cur_d: float,
        gb_wpnts: List[Any],
        gb_max_s: float,
        gb_max_idx: int,
        obs_list: List[tuple],
        converter: Any,
    ) -> Optional[dict]:
        """Obstacle-guided PCHIP d(s) fallback for tight mandatory S-chicanes."""
        wpnt_dist = gb_wpnts[1].s_m - gb_wpnts[0].s_m
        ahead = [o for o in obs_list if 0.05 < o[0] < self.horizon_dist][:3]
        if not ahead:
            return None

        wall_m, obs_m = 0.04, 0.04
        half_car_m = 0.5 * self.car_width + wall_m

        side_opts = []
        for o in ahead:
            ds0, _, dl0, dr0, _, _, _, _, _ = o
            idx = int(((cur_s + ds0) % gb_max_s) / wpnt_dist) % gb_max_idx
            tb_l = gb_wpnts[idx].d_left
            tb_r = gb_wpnts[idx].d_right
            opts = []
            lo_l = dl0 + 0.5 * self.car_width + obs_m
            hi_l = tb_l - half_car_m
            if hi_l >= lo_l - 0.03:
                mid_l = 0.5 * (lo_l + hi_l)
                d_l = min(mid_l, lo_l + 0.25) if hi_l >= lo_l else hi_l
                opts.append(float(np.clip(d_l, min(lo_l, hi_l), max(lo_l, hi_l))))
            lo_r = -tb_r + half_car_m
            hi_r = dr0 - 0.5 * self.car_width - obs_m
            if hi_r >= lo_r - 0.03:
                mid_r = 0.5 * (lo_r + hi_r)
                d_r = max(mid_r, hi_r - 0.25) if hi_r >= lo_r else lo_r
                opts.append(float(np.clip(d_r, min(lo_r, hi_r), max(lo_r, hi_r))))
            if not opts:
                opts.append(hi_l if (tb_l - dl0) >= (tb_r + dr0) else lo_r)
            side_opts.append(opts)

        s_rel = np.arange(0.0, self.horizon_dist + 1e-6, 0.15)
        s_abs = (cur_s + s_rel) % gb_max_s
        gb_idxs = (s_abs / wpnt_dist).astype(int) % gb_max_idx
        gb_vx = np.array([gb_wpnts[idx].vx_mps for idx in gb_idxs])
        tb_left = np.array([gb_wpnts[idx].d_left for idx in gb_idxs])
        tb_right = np.array([gb_wpnts[idx].d_right for idx in gb_idxs])
        upper_d = tb_left - half_car_m
        lower_d = -tb_right + half_car_m

        best = None
        best_cost = float("inf")
        for combo in itertools.product(*side_opts):
            pts_s = [0.0]
            pts_d = [float(np.clip(cur_d, lower_d[0], upper_d[0]))]
            for o, d_pass in zip(ahead, combo):
                if o[0] - pts_s[-1] < 0.12:
                    continue
                pts_s.append(float(o[0]))
                pts_d.append(float(d_pass))
            s_ret = min(self.horizon_dist, pts_s[-1] + 1.5)
            if s_ret > pts_s[-1] + 0.3:
                idx_ret = int(((cur_s + s_ret) % gb_max_s) / wpnt_dist) % gb_max_idx
                d_ret = float(np.clip(
                    0.0,
                    -gb_wpnts[idx_ret].d_right + half_car_m,
                    gb_wpnts[idx_ret].d_left - half_car_m,
                ))
                pts_s.append(s_ret)
                pts_d.append(d_ret)
            if pts_s[-1] < self.horizon_dist - 0.1:
                pts_s.append(self.horizon_dist)
                pts_d.append(pts_d[-1])

            f_d = PchipInterpolator(np.array(pts_s), np.array(pts_d))
            d_full = np.clip(f_d(s_rel), lower_d, upper_d)

            collided = False
            min_clear = 9.9
            for (ds0, dc0, _, _, _, _, hlen, hwid, r_obs) in obs_list:
                skip0 = (0.0 <= ds0 <= 0.25 and len(d_full) > 1 and abs(d_full[1] - dc0) > abs(d_full[0] - dc0))
                s_chk = s_rel[1:] if skip0 else s_rel
                d_chk = d_full[1:] if skip0 else d_full
                ds_diff = np.abs(s_chk - ds0)
                dd_diff = np.abs(d_chk - dc0)
                safe_s = hlen + 0.5 * self.car_width + obs_m
                safe_d = hwid + 0.5 * self.car_width + obs_m
                if np.any((ds_diff / safe_s) ** 2 + (dd_diff / safe_d) ** 2 < 1.0):
                    collided = True
                    break
                min_clear = min(min_clear, float(np.min(np.hypot(ds_diff, dd_diff))) - r_obs - 0.5 * self.car_width)
            if collided:
                continue

            xy = converter.get_cartesian(s_abs, d_full)
            x_arr, y_arr = xy[0], xy[1]
            dx, dy = np.gradient(x_arr), np.gradient(y_arr)
            ds_cart = np.maximum(np.hypot(dx, dy), 1e-4)
            psi = np.arctan2(dy, dx)
            kappa = np.gradient(np.unwrap(psi)) / ds_cart
            max_k = float(np.max(np.abs(kappa)))
            if max_k > 2.85:
                continue

            v_curve_cap = np.sqrt(self.a_lat_max / np.maximum(np.abs(kappa), 1e-3))
            v_cap = 2.35 if max_k < 1.8 else 2.0
            v_cmd = np.minimum(np.minimum(gb_vx * 0.60, v_cap), v_curve_cap)
            for idx_v in range(len(v_cmd) - 2, -1, -1):
                v_cmd[idx_v] = min(
                    v_cmd[idx_v],
                    math.sqrt(v_cmd[idx_v + 1] ** 2 + 2.0 * 3.0 * float(ds_cart[idx_v])),
                )

            d_T_cand = float(pts_d[1]) if len(pts_d) > 1 else float(pts_d[0])
            side_pen = 0.0
            if abs(self.prev_d_T) > 0.25 and d_T_cand * self.prev_d_T < 0.0:
                side_pen = 10.0 if ahead[0][0] < 2.5 else 1.5
            cost = max_k + 2.0 * math.exp(-2.5 * max(0.01, min_clear)) + side_pen
            if cost < best_cost:
                best_cost = cost
                best = {
                    "s": s_abs,
                    "d": d_full,
                    "x": x_arr,
                    "y": y_arr,
                    "psi": psi,
                    "kappa": kappa,
                    "vx": v_cmd,
                    "d_T": d_T_cand,
                    "T": 0.65,
                }
        return best

    def _resample_uniform(self, cand: dict, gb_max_s: float, step: float = 0.1) -> dict:
        """Resample trajectory to ~0.1m spatial spacing for state_machine & PP compatibility."""
        x, y = cand["x"], cand["y"]
        seg = np.hypot(np.diff(x), np.diff(y))
        cum_s = np.concatenate([[0.0], np.cumsum(seg)])
        total_len = cum_s[-1]
        if total_len < 0.5:
            return cand
        s_grid = np.arange(0.0, total_len, step)
        if len(s_grid) < 5:
            return cand

        s_unwrapped = np.unwrap(cand["s"] * (2.0 * np.pi / gb_max_s)) * (gb_max_s / (2.0 * np.pi))
        s_new = np.interp(s_grid, cum_s, s_unwrapped) % gb_max_s
        d_new = np.interp(s_grid, cum_s, cand["d"])
        x_new = np.interp(s_grid, cum_s, x)
        y_new = np.interp(s_grid, cum_s, y)
        vx_new = np.interp(s_grid, cum_s, cand["vx"])
        psi_new = np.interp(s_grid, cum_s, np.unwrap(cand["psi"]))
        kappa_new = np.interp(s_grid, cum_s, cand["kappa"])
        return {
            "s": s_new,
            "d": d_new,
            "x": x_new,
            "y": y_new,
            "psi": psi_new,
            "kappa": kappa_new,
            "vx": vx_new,
            "d_T": cand["d_T"],
            "T": cand["T"],
        }
