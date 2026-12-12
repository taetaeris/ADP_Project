import numpy as np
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
    - Huang et al., 'Trajectory Planning in Frenet Frame via Multi-Objective Optimization' (IEEE Access 2023)
    - Team 5 multi-obstacle horizon & consistency extensions.
    """

    def __init__(
        self,
        car_width: float = 0.31,
        wall_margin: float = 0.14,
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

        # __init__ 함수 내 s 기준 플래너 파라미터 추가는 김태연 수정
        self.ds = 0.1                 # path resolution along s [m]  # 김태연
        self.car_half_len = 0.25      # half car length used for the obstacle box along s [m]  # 김태연
        self.kappa_car = 1.30         # what the car can steer: tan(0.4189) / 0.33 m = 1.35 [1/m]  # 김태연
        self.a_brake = 4.0            # braking along the path [m/s^2] (= ltv_mpc ref_brake)  # 김태연
        self.a_acc = 3.0              # acceleration along the path [m/s^2]  # 김태연
        self.prev_path = None         # (s_abs, d) of the last returned path, for consistency  # 김태연

    # plan_time_based 함수는 강민석 담당 (기존 시간 기준 플래너, 최종 코드에서는 사용하지 않음: 아래 plan 함수로 대체)
    def plan_time_based(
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
        half_car = 0.5 * self.car_width + self.wall_margin
        d_min = -max(0.1, max_right - half_car)
        d_max = max(0.1, max_left - half_car)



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

        best_cand = None
        best_cost = float("inf")

        # Pass 1: nominal safety margins (fast, 40Hz-capable)
        # Pass 2 (fallback only if Pass 1 returns None): relaxed margins, higher kappa cap, slower speeds
        margin_passes = [
            (self.wall_margin, self.obs_margin, self.kappa_max, 17, (0.0,), self.v_scales),
            (0.04, 0.05, 2.25, 21, (0.0, 0.30), [0.65, 0.35]),
        ]

        for (wall_m, obs_m, k_limit, n_d, t_holds, v_scale_list) in margin_passes:
            d_samples = np.unique(np.round(np.concatenate([
                np.linspace(max(d_min, -1.4), min(d_max, 1.4), n_d),
                np.array([0.0])
            ]), 3))
            half_car_m = 0.5 * self.car_width + wall_m
            active_t_samples = self.t_samples_fast if (cur_vs >= 3.2 or wall_m < self.wall_margin) else self.t_samples
            for T in active_t_samples:
                # Total time horizon to cover horizon_dist at current/target speed
                t_plan = np.arange(0.0, T + 1e-6, self.dt)
                for v_scale in v_scale_list:
                    v_T = max(1.0, v_ref * v_scale)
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
                            T_ret = 0.70
                            d_end_list = [0.0, -0.25, 0.25, -0.48, 0.48] if len(obs_list) >= 2 else [0.0]
                            for d_end in d_end_list:
                                for T_hold in t_holds:
                                    t_ret_start = T + T_hold
                                    mask_1 = t_full <= T
                                    mask_h = (t_full > T) & (t_full <= t_ret_start)
                                    mask_2 = (t_full > t_ret_start) & (t_full <= t_ret_start + T_ret)
                                    t1 = t_full[mask_1]
                                    t2 = t_full[mask_2] - t_ret_start
                                    n_hold = int(np.sum(mask_h))
                                    n_after = len(t_full) - len(t1) - n_hold - len(t2)
                                    if n_after < 0 or len(t2) == 0:
                                        continue
                                    p2 = QuinticPolynomial(d_T, 0.0, 0.0, d_end, 0.0, 0.0, T_ret)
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


                            # Stage 2: Multi-Obstacle Collision Check in (s, d) with temporal propagation
                            collided = False
                            min_clearances = []
                            for (ds0, dc0, dl0, dr0, ovs, ovd, hlen, hwid, r_obs) in obs_list:
                                obs_s_t = ds0 + ovs * t_full
                                obs_d_t = dc0 + ovd * t_full
                                ds_diff = np.abs(s_rel - obs_s_t)
                                dd_diff = np.abs(d_full - obs_d_t)

                                safe_s = hlen + 0.5 * self.car_width + obs_m
                                safe_d = hwid + 0.5 * self.car_width + obs_m
                                if np.any((ds_diff < safe_s) & (dd_diff < safe_d)):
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

                            # Multi-Objective Cost Function
                            c_jerk = float(np.sum(j_d_prof**2) * self.dt + np.sum(j_s**2) * self.dt) * 0.01
                            c_lat = self.k_j * c_jerk + self.k_t * T + self.k_d * (d_T ** 2)
                            c_lon = (v_ref - v_T) ** 2
                            c_safety = self.w_o * sum(np.exp(-2.5 * c) for c in min_clearances) if min_clearances else 0.0
                            c_consist = self.w_c * ((d_T - self.prev_d_T) ** 2)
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
            self.prev_d_T = best_cand["d_T"]
            return self._resample_uniform(best_cand, gb_max_s)

        # No collision-free avoidance trajectory found: return None so state_machine enters TRAILING safely
        return None


    # plan 함수는 김태연 담당 (s 기준 경로 생성으로 재작성, 기존 시간 기준 버전은 plan_time_based)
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
        """Lattice planner with the lateral offset as a function of s (not of time).

        The time-based version made the lateral motion depend on the speed: slow near an obstacle, a
        0.7 s return became a 0.7 m sideways jump that the car could not steer (curvature up to 2.25 for a
        car limited to 1.35), and in the hairpin no candidate fitted, so the car stopped for the rest of the
        run. Here every candidate is a function d(s): hold-offset profiles plus profiles anchored on the
        obstacles (approach, pass beside, move across to the next obstacle's side, return). All candidates
        are checked at once as one matrix, curvature is computed in the Frenet frame, and only the chosen
        path is converted to x/y.
        """
        ds = self.ds
        s_rel = np.arange(0.0, self.horizon_dist + 1e-6, ds)
        n_s = len(s_rel)
        wpnt_dist = gb_wpnts[1].s_m - gb_wpnts[0].s_m
        s_abs = (cur_s + s_rel) % gb_max_s
        idx = (s_abs / wpnt_dist).astype(int) % gb_max_idx
        gb_vx = np.array([gb_wpnts[i].vx_mps for i in idx])
        tb_left = np.array([gb_wpnts[i].d_left for i in idx])
        tb_right = np.array([gb_wpnts[i].d_right for i in idx])
        k_ref = np.array([gb_wpnts[i].kappa_radpm for i in idx])
        v_start = max(0.5, float(cur_vs))

        # obstacles ahead in the horizon, nearest first: (ds0, d_center, half length, half width)
        obs = []
        for o in obstacles:
            ds0 = ((o.s_center - cur_s + 0.5) % gb_max_s) - 0.5
            if -0.6 <= ds0 <= self.horizon_dist + 1.0:
                hlen = 0.5 * max(0.30, abs(o.s_end - o.s_start))
                hwid = 0.5 * max(0.30, abs(o.d_left - o.d_right))
                obs.append((ds0, float(o.d_center), hlen, hwid))
        obs.sort(key=lambda o: o[0])

        # previous path on this s grid, for the consistency cost
        prev_d = None
        if self.prev_path is not None:
            ps, pd = self.prev_path
            rel = ((ps - cur_s + 0.5 * gb_max_s) % gb_max_s) - 0.5 * gb_max_s
            if rel[0] <= 0.3 and rel[-1] >= 1.0:
                prev_d = np.interp(s_rel, rel, pd)

        def blend(d_a, d_b, s0, s1):
            """d_a before s0, d_b after s1, quintic smoothstep in s in between."""
            u = np.clip((s_rel - s0) / max(s1 - s0, 1e-3), 0.0, 1.0)
            return d_a + (d_b - d_a) * (10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5)

        best = None
        for (wall_m, obs_m, k_cap) in ((self.wall_margin, self.obs_margin, self.kappa_car),
                                       (0.06, 0.07, 1.55)):  # relaxed pass: the old nominal cap  # 김태연
            half_car_m = 0.5 * self.car_width + wall_m
            upper = tb_left - half_car_m
            lower = -tb_right + half_car_m
            # the car may already be inside the wall margin: allow that much in the first metre
            near = s_rel < 1.0
            upper = np.where(near, np.maximum(upper, cur_d), upper)
            lower = np.where(near, np.minimum(lower, cur_d), lower)
            d_lo = max(-1.4, float(np.min(lower)))
            d_hi = min(1.4, float(np.max(upper)))

            cands = []
            # 1) hold an offset (also the plain raceline, d_T = 0)
            for d_T in np.unique(np.r_[np.linspace(d_lo, d_hi, 13), 0.0]):
                for l_tr in (1.5, 2.5, 4.0):
                    cands.append(blend(cur_d, d_T, 0.0, l_tr))

            # 2) anchored on the obstacles: pass the first one, optionally cross to the second's side
            ahead = [o for o in obs if o[0] + o[2] > -0.2]
            if ahead:
                def zone(o):
                    s_safe = o[2] + self.car_half_len + obs_m
                    return o[0] - s_safe, o[0] + s_safe

                def offsets(o, extras=(0.02, 0.12, 0.25)):
                    base = o[3] + 0.5 * self.car_width + obs_m
                    return [o[1] + side * (base + extra) for side in (1.0, -1.0) for extra in extras]

                o1 = ahead[0]
                z1a, z1b = zone(o1)
                o2 = None
                if len(ahead) > 1 and ahead[1][0] - o1[0] < 4.0:
                    o2 = ahead[1]
                for d1 in offsets(o1):
                    for l_in in (1.5, 3.0):
                        s_in1 = max(0.4, z1a)
                        prof1 = blend(cur_d, d1, max(0.0, s_in1 - l_in), s_in1)
                        if o2 is None:
                            for l_out in (1.5, 2.5, 3.5, None):
                                if l_out is None:
                                    cands.append(prof1)
                                else:
                                    cands.append(prof1 + blend(0.0, -d1, z1b, z1b + l_out))
                        else:
                            z2a, z2b = zone(o2)
                            # stay on d1 past both, or cross over; the crossing may start beside the first
                            # and end beside the second (the box check rejects it if that gets too close)
                            for d2 in [d1] + offsets(o2, (0.02, 0.15)):
                                if d2 == d1:
                                    crossings = [(z1b, z1b + 0.3)]
                                else:
                                    crossings = [(z1b - e1, max(z2a, z1b + 0.3) + e2)
                                                 for e1 in (0.0, 0.3) for e2 in (0.0, 0.4)]
                                for (c0, c1) in crossings:
                                    prof2 = prof1 + blend(0.0, d2 - d1, c0, c1)
                                    for l_out in (2.0, None):
                                        if l_out is None:
                                            cands.append(prof2)
                                        else:
                                            cands.append(prof2 + blend(0.0, -d2, z2b, z2b + l_out))

            # 3) search over the whole corridor (finds a way when no fixed shape above fits)  # 김태연
            boxes = []  # 김태연
            for (ds0, dc, hlen, hwid) in obs:  # 김태연
                safe_s = hlen + self.car_half_len + obs_m  # 김태연
                safe_d = hwid + 0.5 * self.car_width + obs_m  # 김태연
                dd0 = abs(cur_d - dc)  # 김태연
                if abs(ds0) < safe_s and dd0 < safe_d and dd0 >= 0.5 * self.car_width + 0.10:  # 김태연
                    safe_d = dd0 - 0.02  # 김태연
                boxes.append((ds0, dc, safe_s, safe_d + 0.02, hwid))  # 김태연
            d_dp = self._dp_path(s_rel, cur_d, upper, lower, k_ref, boxes, prev_d, 0.9 * k_cap)  # 김태연
            if d_dp is not None:  # 김태연
                cands.append(d_dp)  # 김태연

            D = np.array(cands)
            ok = np.all((D <= upper) & (D >= lower), axis=1)

            # obstacle boxes; if the car is already beside one (inside its margin), only forbid getting closer
            safe_cost = np.zeros(len(D))
            for (ds0, dc, hlen, hwid) in obs:
                safe_s = hlen + self.car_half_len + obs_m
                safe_d = hwid + 0.5 * self.car_width + obs_m
                dd0 = abs(cur_d - dc)
                if abs(ds0) < safe_s and dd0 < safe_d and dd0 >= 0.5 * self.car_width + 0.10:
                    safe_d = dd0 - 0.02
                in_s = np.abs(s_rel - ds0) < safe_s
                if not np.any(in_s):
                    continue
                lat = np.abs(D[:, in_s] - dc)
                ok &= ~np.any(lat < safe_d, axis=1)
                clear = np.min(lat, axis=1) - hwid - 0.5 * self.car_width
                safe_cost += np.exp(-np.maximum(clear, 0.0) / 0.1)
            if not np.any(ok):
                continue
            D, safe_cost = D[ok], safe_cost[ok]

            # curvature of d(s) around the raceline (Frenet, small heading error)
            d1s = np.gradient(D, ds, axis=1)
            d2s = np.gradient(d1s, ds, axis=1)
            den = np.maximum(1.0 - k_ref * D, 0.2)
            kappa = k_ref / den + d2s / den ** 2
            kmax = np.max(np.abs(kappa[:, 2:-2]), axis=1)
            ok = kmax <= k_cap
            if not np.any(ok):
                continue
            D, safe_cost, kappa, d2s = D[ok], safe_cost[ok], kappa[ok], d2s[ok]

            v_cap = np.sqrt(self.a_lat_max / np.maximum(np.abs(kappa), 1e-3))
            v_tgt = np.minimum(gb_vx, v_cap)
            v_reach = np.sqrt(np.maximum(v_start ** 2 - 2.0 * self.a_brake * s_rel, 0.0))
            c_brake = np.sum(np.maximum(v_reach - v_cap, 0.0), axis=1) * ds
            c_time = np.sum(ds / np.maximum(v_tgt, 0.5), axis=1)
            c_dev = np.sum(D ** 2, axis=1) * ds
            c_smooth = np.sum(d2s ** 2, axis=1) * ds
            c_cons = np.sum((D - prev_d) ** 2, axis=1) * ds if prev_d is not None else 0.0
            cost = (1.0 * c_time + 0.35 * c_dev + 0.25 * c_smooth + 1.0 * safe_cost
                    + 0.8 * c_cons + 2.0 * c_brake)
            i = int(np.argmin(cost))
            best = (D[i], kappa[i], v_tgt[i])
            break

        if best is None:
            self.prev_path = None
            return None

        d_best, k_best, v_best = best
        # speed profile the car can follow: accelerate from the current speed, brake ahead of slow parts
        v = v_best.copy()
        v[0] = min(v[0], max(v_start, 0.5))
        for j in range(1, n_s):
            v[j] = min(v[j], np.sqrt(v[j - 1] ** 2 + 2.0 * self.a_acc * ds))
        for j in range(n_s - 2, -1, -1):
            v[j] = min(v[j], np.sqrt(v[j + 1] ** 2 + 2.0 * self.a_brake * ds))
        v = np.maximum(v, 0.5)

        xy = converter.get_cartesian(s_abs, d_best)
        x_arr, y_arr = np.asarray(xy[0]), np.asarray(xy[1])
        psi = np.arctan2(np.gradient(y_arr), np.gradient(x_arr))
        # side for the state machine: offset where the nearest obstacle is passed
        if obs:
            j = int(np.clip(round(max(obs[0][0], 0.0) / ds), 0, n_s - 1))
            d_side = float(d_best[j] - obs[0][1])
        else:
            d_side = float(d_best[-1])
        self.prev_d_T = d_side
        self.prev_path = (s_abs.copy(), d_best.copy())
        return {
            "s": s_abs, "d": d_best, "x": x_arr, "y": y_arr, "psi": psi,
            "kappa": k_best, "vx": v, "d_T": d_side, "T": 0.0,
        }


    # _dp_path 함수는 김태연 담당
    def _dp_path(self, s_rel, cur_d, upper, lower, k_ref, boxes, prev_d, k_cap):
        """Dynamic programming over a lateral grid every 0.5 m inside the free corridor.

        State = (previous node, current node), so the curvature at each station can be limited.
        The node path is then smoothed with a cubic spline; the caller re-checks it like any candidate.
        """
        try:
            from scipy.interpolate import CubicSpline
        except ImportError:
            return None
        step = 5
        h = step * self.ds
        st = np.arange(0, len(s_rel), step)
        K, n = len(st), 15
        lo, hi = lower[st], upper[st]
        if np.any(hi < lo):
            return None
        G = lo[:, None] + (hi - lo)[:, None] * np.linspace(0.0, 1.0, n)[None, :]
        G[0, :] = cur_d
        INF = 1e9

        def blocked(s, d):
            b = np.zeros(np.shape(d), dtype=bool)
            for (ds0, dc, ss, sd, _) in boxes:
                b |= (np.abs(s - ds0) < ss) & (np.abs(d - dc) < sd)
            return b

        def prox(s, d):
            c = np.zeros(np.shape(d))
            for (ds0, dc, ss, _, hw) in boxes:
                clear = np.abs(d - dc) - hw - 0.5 * self.car_width
                c += np.where(np.abs(s - ds0) < ss, np.exp(-np.maximum(clear, 0.0) / 0.1), 0.0)
            return c

        # edge validity between station k and k+1 (sampled every 0.1 m, linear in between)
        E = []
        for k in range(K - 1):
            ok = np.ones((n, n), dtype=bool)
            for u_i in range(1, step + 1):
                u = u_i / step
                j = min(st[k] + u_i, len(s_rel) - 1)
                d = G[k][:, None] + (G[k + 1][None, :] - G[k][:, None]) * u
                ok &= (d <= upper[j] + 1e-6) & (d >= lower[j] - 1e-6) & ~blocked(s_rel[j], d)
            E.append(ok)

        node_c = []
        for k in range(K):
            g = G[k]
            c = 0.35 * g ** 2 * h + 1.0 * prox(s_rel[st[k]], g)
            if prev_d is not None:
                c = c + 0.8 * (g - prev_d[st[k]]) ** 2 * h
            node_c.append(c)

        # V[i, j]: best cost with node i at station k-1 and node j at station k
        V = np.full((n, n), INF)
        V[0, :] = np.where(E[0][0, :], node_c[1], INF)
        back = []
        for k in range(1, K - 1):
            d2 = (G[k + 1][None, None, :] - 2.0 * G[k][None, :, None] + G[k - 1][:, None, None]) / h ** 2
            den = np.maximum(1.0 - k_ref[st[k]] * G[k], 0.2)[None, :, None]
            kap = k_ref[st[k]] / den + d2 / den ** 2
            c = V[:, :, None] + 0.25 * d2 ** 2 * h + node_c[k + 1][None, None, :]
            c = np.where((np.abs(kap) <= k_cap) & E[k][None, :, :], c, INF)
            arg = np.argmin(c, axis=0)
            V = np.take_along_axis(c, arg[None], axis=0)[0]
            back.append(arg)
        if np.min(V) >= INF:
            return None
        j, l = np.unravel_index(int(np.argmin(V)), V.shape)
        idx = [l, j]
        for arg in reversed(back):
            i = arg[idx[-1], idx[-2]]
            idx.append(i)
        idx = idx[::-1]
        d_st = np.array([G[k, idx[k]] for k in range(K)])
        cs = CubicSpline(s_rel[st], d_st, bc_type=((1, 0.0), (1, 0.0)))
        return cs(s_rel)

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
