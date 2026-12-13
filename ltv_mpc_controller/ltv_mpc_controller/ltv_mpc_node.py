"""LTV-MPC: linear time-varying model predictive control tracking the local planner trajectory.

Why this controller (measured on Berlin with the friction-limited raceline at 100 % speed):
  * MAP looks at one point ~4 m ahead at 7 m/s and cuts corners  -> needs the whole path shape
  * PP uses a no-slip geometric law and weaves on straights        -> needs a model + damping
  * MPPI (sampling) was noisy and slower than its period           -> needs a deterministic, fast solver
LTV-MPC predicts 1 s ahead along the planner trajectory, uses its curvature as steering feed-forward,
and treats steering angle, steering rate and acceleration limits of the simulator as hard constraints.
The QP is solved with OSQP every cycle.

State  x = [e_y, e_psi, v, delta]   (lateral error to the path, heading error, speed, steering angle)
Input  u = [omega, a]               (steering rate, longitudinal acceleration)
Kinematic bicycle linearised around the reference (v_r, kappa_r):
  e_y'   = v_r * e_psi
  e_psi' = v_r / (L cos^2 delta_r) * (delta - delta_r),  delta_r = atan(L kappa_r)
  v'     = a
  delta' = omega
Reference: Kong et al., "Kinematic and Dynamic Vehicle Models for Autonomous Driving Control
Design", IEEE IV 2015; lecture week 4 (kinematic MPC, linearisation, QP).

Robustness additions (measured on Berlin with 4 static obstacles):
  * Reference switch blending: in OVERTAKE the planner re-plans and the path jumps sideways by up to
    0.6 m between two messages. The jump in (e_y, e_psi) is stored as an offset that decays with
    time constant blend_tau, so the controller moves to the new path smoothly instead of slamming
    the steering.
  * Track corridor: soft constraints on the predicted lateral position, taken from the track bounds
    of /global_waypoints (OT waypoints carry no bounds), with a slack variable per step.
  * Large-error guard: when the pose and the path disagree a lot (start-up, relocalisation) the
    linearisation is invalid, so the car is not allowed to accelerate (it is not braked hard either).
  * QP failure fallback: Stanley steering at low speed instead of coasting to a standstill.
  * TRAILING gap control: PP/MAP slow down behind the obstacle ahead when the state machine is in
    TRAILING (no safe overtaking path); without it the MPC drove into the obstacle at raceline speed.

Lap time additions (Berlin, no obstacles, gt pose):
  * Speed command feed-forward (speed_ff): the simulator converts the speed command into an
    acceleration a = kp * (cmd - v), so the command is v + a_plan / kp (kp measured from runs).
    Before, the car lagged the reference speed: limit 0.8 took 10.1 s, now 9.8 s; limit 0.9 now
    runs clean in 8.8 s (pf pose: 0.8 is the highest clean limit, 9.9 s).
  * a_dec 6.0: harder planned braking made the pf pose drift in the braking zones.
  * Delay compensation grows with the measured compute time, and /global_waypoints is read once:
    runs where the loop took 20-30 ms (p95) all crashed at limit 0.9.
"""
import time

import numpy as np
import osqp
import rclpy
import scipy.sparse as sp
from rclpy.node import Node
from rclpy.qos import QoSProfile
from rclpy.callback_groups import ReentrantCallbackGroup, MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor

from ackermann_msgs.msg import AckermannDriveStamped
from f110_msgs.msg import ObstacleArray, WpntArray
from geometry_msgs.msg import Point, PoseStamped
from rcl_interfaces.msg import SetParametersResult
from nav_msgs.msg import Odometry
from std_msgs.msg import Float32, String
from visualization_msgs.msg import Marker


# yaw_from_quat 함수는 김태연 담당
def yaw_from_quat(q):
    return np.arctan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


# wrap 함수는 김태연 담당
def wrap(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


class LTVMPC(Node):
    NX, NU = 4, 2

    # __init__ 함수는 김태연 담당 (a_lat_max, ref_brake, soft_start_speed, soft_start_acc, wall_clearance, trailing_gap 값 조정은 강민석 수정)
    def __init__(self):
        super().__init__('ltv_mpc')
        p = {
            'rate_hz': 50.0,
            'N': 20,
            'dt': 0.05,
            'wheelbase': 0.33,
            'steer_max': 0.4189,
            'sv_max': 3.2,
            'a_max': 9.51,
            'v_switch': 7.319,
            'a_dec': 6.0,            # [m/s^2] planned braking limit; 8.6 with speed_ff made pf lose the pose in the
                                     # hard braking zones (pf: e_y 0.4-0.8 m vs 0.3-0.4 m); 6.0 was faster too
            'a_lat_max': 8.4,        # [m/s^2] friction-circle lateral accel steering cap  # 강민석
            'delay': 0.04,           # compute + actuation delay compensated by forward prediction [s]
            # add the compute time above delay_ref_compute (moving average) to the prediction: under
            # CPU load the loop took 20-30 ms (p95) and every such run crashed at limit 0.9
            'delay_adapt': True,
            # braking-feasible reference: the raceline asks for ~7.7 m/s^2 braking at limit 0.8, more
            # than a_dec, and the MPC (1 s horizon) started braking too late: the car entered the first
            # corner 1-1.5 m/s too fast and hit the wall (pf, 1 of 3 runs). A backward pass over the
            # local path caps v so it can be reached with ref_brake. 0 disables.
            # __init__ 함수 내 ref_brake, wall_clearance, trailing_gap 조정은 강민석 수정
            'ref_brake': 3.6,        # [m/s^2]  # 강민석  # 강민석
            # soft start: at start-up and after a pose jump (2D Pose Estimate) the pf pose is not yet
            # converged (errors up to 1.8 m / 0.8 rad measured against ground truth); reaching 7.5 m/s
            # within 1.5 s crashed. The speed cap rises from soft_start_speed by soft_start_acc.
            'soft_start_speed': 1.8, # [m/s], 0 disables  # 강민석
            'soft_start_acc': 1.8,   # [m/s^2]  # 강민석
            # start hold: perception publishes a static obstacle 2-3 s after the lidar first sees it
            # (measured standing still, seed 11). The start is 0.5 m before the finish line, so the
            # car reached a cube 6 m ahead before it was published and drove into it. Wait up to
            # start_hold s, or until an obstacle has been published. Lap time and the 3 min window
            # start at the first finish-line crossing, so the wait costs nothing. 0 disables.
            'start_hold': 3.0,       # [s]
            'delay_ref_compute': 0.006,  # [s] compute time already covered by 'delay'
            'q_ey': 40.0,
            'q_epsi': 8.0,
            'q_v': 2.0,
            'q_terminal': 3.0,       # terminal state weight multiplier
            'r_delta_ff': 1.0,       # (delta - delta_r)^2, keeps the steering near the feed-forward
            'r_omega': 0.3,
            'r_a': 0.02,
            'cmd_speed_step': 2,     # predicted step whose speed is sent as command (speed_ff False)
            # speed command feed-forward: the simulator turns the speed command into an acceleration
            # a = kp * (cmd - v). Sending a predicted speed (cmd_speed_step) gave much less acceleration
            # than planned, so the car lagged the reference speed (berlin limit 0.8: 10.1 s -> 9.76 s).
            # cmd = v + a_plan/kp gives the planned acceleration. kp measured from recorded runs
            # (sim + ROS delay); the f1tenth_gym values 4.755 / 19.02 are too high: the car braked
            # too little and entered the corners ~2 m/s too fast.
            'speed_ff': True,
            'kp_acc': 3.4,
            'kp_brake': 7.2,
            # lateral error integral: near the friction limit the tyres slip, which the kinematic model
            # does not know, and the car settled 0.3-0.47 m outside the path in long fast corners
            # (berlin s=30-48, limit 0.9). I' = ki*e_y - I/leak, the MPC then aims at -I.
            # Off by default: at limit 0.9 it halved the offset (0.43 -> 0.18 m) but not the lap time, and
            # the integral carried into the next corner (2 wall hits in 1 of 2 runs). Try ki 2.0.
            'ey_int_ki': 0.0,        # [1/s], 0 disables
            'ey_int_leak': 1.0,      # [s]
            'ey_int_max': 0.3,       # [m]
            'ey_int_vmin': 4.0,      # [m/s] integrate only above this speed (slip is a high-speed effect;
                                     # integrating at standstill wound up and steered the car into the wall)
            # reference switch blending
            'blend_tau': 0.15,       # decay time constant of the switch offset [s] (0 disables)
            'blend_min': 0.03,       # jumps of e_y below this [m] are taken as they are
            'blend_max': 0.8,        # offset is clipped to this [m]; larger jumps are not blended
            'jump_dist': 0.5,        # pose moving more than this in one cycle = relocalisation [m]
            # track corridor (soft)
            'corridor': True,
            'wall_clearance': 0.27,  # half car width 0.155 + margin [m]  # 강민석
            # obstacles in the corridor: where the path passes beside an obstacle, the car must stay on
            # that side. All OVERTAKE collisions were the car drifting a few cm off a path that passed
            # the obstacle closely. Not applied where the path goes through the obstacle (TRAILING).
            'obs_corridor': True,
            'obs_clearance': 0.20,   # [m] from the obstacle edge to the car centre (half width 0.155)
            'obs_s_ext': 0.35,       # [m] added before/after the obstacle along s (half car length 0.29)
            'rho_q': 2000.0,         # quadratic slack weight
            'rho_l': 200.0,          # linear slack weight
            # large-error guard
            'guard_epsi': 0.6,       # [rad]
            'guard_ey': 0.8,         # [m]
            'guard_speed': 1.5,      # no acceleration above max(this, current speed) while active [m/s]
            # fallback when the QP has no solution
            'fallback_k': 1.0,       # Stanley gain
            'fallback_speed': 0.8,   # [m/s]
            # TRAILING gap control, same law and gains as controller/pp.py (config/SIM/l1_params.yaml)
            'trailing': True,        # False: ignore TRAILING (old behaviour, drives into the obstacle)
            'trailing_gap': 2.0,     # [m], s distance to the obstacle centre  # 강민석
            'trailing_p_gain': 0.5,
            'trailing_i_gain': 0.001,
            'trailing_d_gain': 0.2,
            'blind_trailing_speed': 1.5,
        }
        for k, v in p.items():
            self.declare_parameter(k, v)
        self.P = {k: self.get_parameter(k).value for k in p}
        self.add_on_set_parameters_callback(self._on_params)   # live tuning with `ros2 param set`

        self.pose = None
        self.speed = 0.0
        self.delta = 0.0
        self.last_steer = 0.0
        self.last_speed = 0.0
        self.last_time = None
        self._ref_new = None
        self.ref = None
        self.off_y = 0.0
        self.off_psi = 0.0
        self.last_xy = None
        self.i_ey = 0.0
        self.compute_ema = 0.0
        self.t_start = None          # set on the first control cycle and on every pose jump
        self.hold_since = None  # 김도형 — __init__ 함수의 출발 대기 타이머 분리
        self.t_obs = None            # time of the last non-empty /perception/obstacles message
        self.gb = None
        self.sm_state = ''
        self.obstacles = []
        self.i_gap = 0.0

        q = QoSProfile(depth=10)
        q1 = QoSProfile(depth=1)
        # subscriptions in their own group on a multi-threaded executor so a slow cycle never makes
        # the controller work on a stale pose (lesson from the MPPI tests)
        self.cb_subs = ReentrantCallbackGroup()
        self.cb_timer = MutuallyExclusiveCallbackGroup()
        self.create_subscription(PoseStamped, '/car_state/pose', self.pose_cb, q1, callback_group=self.cb_subs)
        self.create_subscription(Odometry, '/car_state/odom', self.odom_cb, q1, callback_group=self.cb_subs)
        self.create_subscription(WpntArray, '/local_waypoints', self.ref_cb, q1, callback_group=self.cb_subs)
        self.gb_sub = self.create_subscription(WpntArray, '/global_waypoints', self.gb_cb, q1,
                                               callback_group=self.cb_subs)
        self.create_subscription(String, '/state', self.state_cb, q1, callback_group=self.cb_subs)
        self.create_subscription(ObstacleArray, '/perception/obstacles', self.obs_cb, q1, callback_group=self.cb_subs)
        # no /car_state/frenet/odom subscription: the ego s comes from the local path (s_m) and the speed
        # from odom; an extra high-rate callback raised the loop time past the 20 ms period (tested)
        self.drive_pub = self.create_publisher(AckermannDriveStamped, '/drive', q)
        self.lat_pub = self.create_publisher(Float32, '/ltv_mpc/latency', q)
        self.dbg_pub = self.create_publisher(String, '/ltv_mpc/debug', q)
        self.mrk_pub = self.create_publisher(Marker, '/ltv_mpc/prediction', q)
        self.create_timer(1.0 / self.P['rate_hz'], self.loop, callback_group=self.cb_timer)
        self.get_logger().info(f'LTV-MPC started (N={self.P["N"]}, dt={self.P["dt"]})')

    # ---------------- callbacks ----------------
    # _on_params 함수는 김태연 담당
    def _on_params(self, params):
        for prm in params:
            if prm.name in self.P:
                self.P[prm.name] = prm.value
        return SetParametersResult(successful=True)

    # pose_cb 함수는 김태연 담당
    def pose_cb(self, msg):
        self.pose = (msg.pose.position.x, msg.pose.position.y, yaw_from_quat(msg.pose.orientation))

    # odom_cb 함수는 김태연 담당
    def odom_cb(self, msg):
        self.speed = float(msg.twist.twist.linear.x)

    # state_cb 함수는 김태연 담당
    def state_cb(self, msg):
        self.sm_state = msg.data

    # obs_cb 함수는 김태연 담당
    def obs_cb(self, msg):
        self.obstacles = msg.obstacles
        if msg.obstacles:
            self.t_obs = time.time()

    # _trailing_speed 함수는 김태연 담당
    def _trailing_speed(self, el, ref, s0, v):
        """Speed cap in TRAILING: PID on the s gap to the closest obstacle ahead (as in controller/pp.py)."""
        P = self.P
        if not P['trailing'] or not self.sm_state.endswith('TRAILING') or not self.obstacles or self.gb is None:
            self.i_gap = 0.0
            return float('inf'), None
        L = self.gb['len']
        sg = ref['s_gb']
        sg = sg[0] + np.concatenate([[0.0], np.cumsum((np.diff(sg) + 0.5 * L) % L - 0.5 * L)])
        ego_s, ego_vs = float(np.interp(s0, ref['s'], sg)) % L, v
        opp = min(self.obstacles, key=lambda o: (o.s_start - ego_s) % L)
        gap = (opp.s_center - ego_s) % L
        err = P['trailing_gap'] - gap
        self.i_gap = float(np.clip(self.i_gap + err * el, -10.0, 10.0))
        cmd = opp.vs - P['trailing_p_gain'] * err - P['trailing_i_gain'] * self.i_gap \
            - P['trailing_d_gain'] * (ego_vs - opp.vs)
        cmd = max(cmd, 0.0)
        if not opp.is_visible and gap > P['trailing_gap']:
            cmd = max(P['blind_trailing_speed'], cmd)
        return float(cmd), float(gap)

    # gb_cb 함수는 김태연 담당
    def gb_cb(self, msg):
        if len(msg.wpnts) < 3:
            return
        s = np.array([w.s_m for w in msg.wpnts])
        self.gb = {
            's': s,
            'len': float(s[-1] + (s[-1] - s[-2])),
            'dl': np.array([w.d_left for w in msg.wpnts]),
            'dr': np.array([w.d_right for w in msg.wpnts]),
        }
        # the global path is static: unsubscribe. Deserialising ~500 waypoints at 2 Hz held the GIL for
        # milliseconds and delayed the control loop.
        if self.gb_sub is not None:
            self.destroy_subscription(self.gb_sub)
            self.gb_sub = None

    # ref_cb 함수는 김태연 담당
    def ref_cb(self, msg):
        if len(msg.wpnts) < 3:
            return
        xy = np.array([[w.x_m, w.y_m] for w in msg.wpnts])
        seg = np.hypot(*np.diff(xy, axis=0).T)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        psi = np.unwrap(np.array([w.psi_rad for w in msg.wpnts]))
        kap = np.array([w.kappa_radpm for w in msg.wpnts])
        v = np.array([w.vx_mps for w in msg.wpnts])
        a_b = float(self.P['ref_brake'])
        if a_b > 0.0:
            ds = np.diff(s)
            for i in range(len(v) - 2, -1, -1):
                v[i] = min(v[i], np.sqrt(v[i + 1] ** 2 + 2.0 * a_b * ds[i]))
        s_gb = np.array([w.s_m for w in msg.wpnts])
        d_gb = np.array([w.d_m for w in msg.wpnts])
        self._ref_new = {'xy': xy, 's': s, 'psi': psi, 'kappa': kap, 'v': v, 's_gb': s_gb, 'd_gb': d_gb}

    # ---------------- helpers ----------------
    # _project 함수는 김태연 담당
    def _project(self, ref, x, y):
        """Arc length of the closest point on the path and the signed lateral error (left +)."""
        xy = ref['xy']
        i = int(np.argmin(np.hypot(xy[:, 0] - x, xy[:, 1] - y)))
        i = min(max(i, 0), len(xy) - 2)
        a, b = xy[i], xy[i + 1]
        t = b - a
        L = max(np.hypot(*t), 1e-6)
        u = float(np.clip(np.dot([x - a[0], y - a[1]], t) / L ** 2, -1.0, 2.0))
        s = ref['s'][i] + u * L
        e_y = float((t[0] * (y - a[1]) - t[1] * (x - a[0])) / L)
        return s, e_y

    # _errors 함수는 김태연 담당
    def _errors(self, ref, x, y, yaw):
        s0, e_y = self._project(ref, x, y)
        e_psi = float(wrap(yaw - float(np.interp(s0, ref['s'], ref['psi']))))
        return s0, e_y, e_psi

    # _corridor 함수는 김태연 담당
    def _corridor(self, ref, s_h):
        """Bounds on the lateral error to the path at arc lengths s_h, from the global track bounds."""
        gb = self.gb
        if gb is None or not self.P['corridor']:
            return None
        # global s of the local points, unwrapped across the start line
        L = gb['len']
        sg = ref['s_gb']
        sg = sg[0] + np.concatenate([[0.0], np.cumsum((np.diff(sg) + 0.5 * L) % L - 0.5 * L)])
        s_glob = np.interp(s_h, ref['s'], sg) % L
        d_ref = np.interp(s_h, ref['s'], ref['d_gb'])
        dl = np.interp(s_glob, gb['s'], gb['dl'], period=L)
        dr = np.interp(s_glob, gb['s'], gb['dr'], period=L)
        c = self.P['wall_clearance']
        ub = dl - d_ref - c
        lb = -(dr + d_ref) + c
        if self.P['obs_corridor'] and self.obstacles:
            co, ext = self.P['obs_clearance'], self.P['obs_s_ext']
            for o in self.obstacles:
                length = ((o.s_end - o.s_start) % L) + 2.0 * ext
                if length > 5.0:
                    continue
                on = ((s_glob - o.s_start + ext) % L) <= length
                if not np.any(on):
                    continue
                left = on & (d_ref >= o.d_left)      # path passes left of the obstacle
                right = on & (d_ref <= o.d_right)    # path passes right of it
                lb = np.where(left, np.maximum(lb, o.d_left + co - d_ref), lb)
                ub = np.where(right, np.minimum(ub, o.d_right - co - d_ref), ub)
        bad = ub < lb                     # track narrower than the car: aim for the middle
        mid = 0.5 * (ub + lb)
        ub[bad], lb[bad] = mid[bad], mid[bad]
        return lb, ub

    # _build_and_solve 함수는 김태연 담당
    def _build_and_solve(self, x0, vr, vlin, kr, dt, bounds):
        """Assemble the QP (OSQP form 0.5 z'Pz + q'z, l <= Az <= u) and solve it.

        z = [x_0..x_N, u_0..u_{N-1}, sigma_1..sigma_N]; sigma are corridor slacks (zero if no corridor).
        """
        P_, nx, nu = self.P, self.NX, self.NU
        N, L = int(P_['N']), P_['wheelbase']
        nX, nU = nx * (N + 1), nu * N
        nS = N if bounds is not None else 0
        nz = nX + nU + nS
        dr = np.arctan(L * kr)                       # steering feed-forward along the horizon
        b = vlin / (L * np.cos(dr) ** 2)

        # cost
        Pd = np.zeros(nz)
        qv = np.zeros(nz)
        for k in range(1, N + 1):
            w = P_['q_terminal'] if k == N else 1.0
            o = nx * k
            Pd[o + 0] = 2 * w * P_['q_ey']
            Pd[o + 1] = 2 * w * P_['q_epsi']
            Pd[o + 2] = 2 * w * P_['q_v']
            qv[o + 2] = -2 * w * P_['q_v'] * vr[k - 1]
            Pd[o + 3] = 2 * P_['r_delta_ff']
            qv[o + 3] = -2 * P_['r_delta_ff'] * dr[k - 1]
        for k in range(N):
            o = nX + nu * k
            Pd[o] = 2 * P_['r_omega']
            Pd[o + 1] = 2 * P_['r_a']
        if nS:
            Pd[nX + nU:] = 2 * P_['rho_q']
            qv[nX + nU:] = P_['rho_l']
        Pm = sp.diags(Pd, format='csc')

        # dynamics (equality) rows
        rows, cols, vals = [], [], []
        leq = np.zeros(nX)
        for i in range(nx):                          # x_0 = x0
            rows.append(i); cols.append(i); vals.append(1.0)
        leq[:nx] = x0
        for k in range(N):
            r0, xk, xk1, uk = nx * (k + 1), nx * k, nx * (k + 1), nX + nu * k
            # e_y
            rows += [r0, r0, r0]; cols += [xk1, xk, xk + 1]; vals += [1.0, -1.0, -dt * vlin[k]]
            # e_psi
            rows += [r0 + 1, r0 + 1, r0 + 1]; cols += [xk1 + 1, xk + 1, xk + 3]; vals += [1.0, -1.0, -dt * b[k]]
            leq[r0 + 1] = -dt * b[k] * dr[k]
            # v
            rows += [r0 + 2, r0 + 2, r0 + 2]; cols += [xk1 + 2, xk + 2, uk + 1]; vals += [1.0, -1.0, -dt]
            # delta
            rows += [r0 + 3, r0 + 3, r0 + 3]; cols += [xk1 + 3, xk + 3, uk]; vals += [1.0, -1.0, -dt]
        Aeq = sp.csc_matrix((vals, (rows, cols)), shape=(nX, nz))

        # bounds: steering angle on predicted states, steering rate and acceleration on inputs, slack >= 0
        Ain = sp.eye(nz, format='csc')
        lo = np.full(nz, -np.inf)
        hi = np.full(nz, np.inf)
        # _build_and_solve 함수 내 속도 기반 횡가속도(마찰원) 조향각 제한은 강민석 수정
        a_lat_max = float(P_['a_lat_max'])  # 강민석
        sv_step = float(P_['sv_max']) * dt  # 강민석
        for k in range(1, N + 1):
            d_lim = P_['steer_max']  # 강민석
            if a_lat_max > 0.0:  # 강민석
                v_k = max(float(vlin[k - 1]), 1.0)  # 강민석
                d_lim = min(d_lim, float(np.arctan(a_lat_max * L / (v_k * v_k))))  # 강민석
            hi_k = max(d_lim, float(x0[3]) - k * sv_step + 0.01)  # 강민석
            lo_k = min(-d_lim, float(x0[3]) + k * sv_step - 0.01)  # 강민석
            lo[nx * k + 3], hi[nx * k + 3] = max(-P_['steer_max'], lo_k), min(P_['steer_max'], hi_k)  # 강민석
            lo[nx * k + 2] = 0.0
        a_acc = np.where(vlin > P_['v_switch'], P_['a_max'] * P_['v_switch'] / np.maximum(vlin, 1e-3), P_['a_max'])
        for k in range(N):
            o = nX + nu * k
            lo[o], hi[o] = -P_['sv_max'], P_['sv_max']
            lo[o + 1], hi[o + 1] = -P_['a_dec'], a_acc[k]
        if nS:
            lo[nX + nU:] = 0.0

        blocks, l_parts, u_parts = [Aeq, Ain], [leq, lo], [leq, hi]
        if nS:
            # corridor: e_y_k - sigma_k <= ub_k  and  e_y_k + sigma_k >= lb_k   (k = 1..N)
            lb, ub = bounds
            r, c, v = [], [], []
            for k in range(N):
                ey, sg = nx * (k + 1), nX + nU + k
                r += [k, k, N + k, N + k]; c += [ey, sg, ey, sg]; v += [1.0, -1.0, 1.0, 1.0]
            blocks.append(sp.csc_matrix((v, (r, c)), shape=(2 * N, nz)))
            l_parts.append(np.concatenate([np.full(N, -np.inf), lb]))
            u_parts.append(np.concatenate([ub, np.full(N, np.inf)]))

        A = sp.vstack(blocks, format='csc')
        l = np.concatenate(l_parts)
        u = np.concatenate(u_parts)
        solver = osqp.OSQP()
        solver.setup(Pm, qv, A, l, u, verbose=False, warm_start=True, polish=False,
                     eps_abs=1e-4, eps_rel=1e-4, max_iter=4000)
        res = solver.solve()
        ok = res.info.status in ('solved', 'solved inaccurate')
        if not ok or res.x is None:
            return None
        slack = float(np.max(res.x[nX + nU:])) if nS else 0.0
        return res.x[:nX].reshape(N + 1, nx), res.x[nX:nX + nU].reshape(N, nu), slack

    # ---------------- main loop ----------------
    # loop 함수는 김태연 담당 (감속 시 속도 지연 과속 상한은 강민석 수정)
    def loop(self):
        P = self.P
        if self.pose is None or (self.ref is None and self._ref_new is None):
            return
        tic = time.perf_counter()
        now = time.time()
        el = 0.0
        if self.last_time is not None:
            el = now - self.last_time
            self.delta += float(np.clip(self.last_steer - self.delta, -P['sv_max'] * el, P['sv_max'] * el))
        L, N = P['wheelbase'], int(P['N'])

        # compensate the delay: predict where the car will be when the command takes effect
        x, y, yaw = self.pose
        v = max(self.speed, 0.0)
        tau = P['delay']
        if P['delay_adapt']:
            tau += max(0.0, self.compute_ema - P['delay_ref_compute'])
        d_tau = self.delta + float(np.clip(self.last_steer - self.delta, -P['sv_max'] * tau, P['sv_max'] * tau))
        x += v * np.cos(yaw) * tau
        y += v * np.sin(yaw) * tau
        yaw += v * np.tan(d_tau) / L * tau

        # decay the switch offset, then absorb the jump of a newly arrived path into it
        btau = P['blend_tau']
        if btau > 0.0:
            k_dec = float(np.exp(-el / btau))
            self.off_y *= k_dec
            self.off_psi *= k_dec
        bmax = P['blend_max']
        # a pose jump (relocalisation, /initialpose) is not a path switch: drop the offset instead of
        # blending, otherwise the stale offset shifts the corridor and pushes the car into the wall (tested)
        jumped = self.last_xy is not None and np.hypot(x - self.last_xy[0], y - self.last_xy[1]) > P['jump_dist']
        self.last_xy = (x, y)
        # restart the soft start only for a real reset (2D Pose Estimate / teleport: the simulator sets
        # the car down at rest). A pf correction while driving also jumps the pose; restarting then cut
        # the speed from 4.6 to 2.2 m/s at once and the car swerved into the wall (tested).
        # loop 함수 내 정지 상태 soft_start 시작 시점 보정은 강민석 수정
        if self.hold_since is None or (jumped and v < 0.5):  # 김도형 — loop 함수의 최초 출발 및 저속 위치 재설정 확인
            self.hold_since = now  # 김도형 — 대기 시작 시각 기록
        if (jumped and v < 0.5) or self.t_start is None or v < 0.15:  # 강민석
            self.t_start = now
        if jumped:
            self.off_y = self.off_psi = 0.0
        new = self._ref_new
        if new is not None and new is not self.ref:
            if self.ref is not None and btau > 0.0 and not jumped:
                _, ey_old, epsi_old = self._errors(self.ref, x, y, yaw)
                _, ey_new, epsi_new = self._errors(new, x, y, yaw)
                jump = ey_new - ey_old
                if abs(jump) > bmax:          # not a re-plan of the same manoeuvre: take the new path as is
                    self.off_y = self.off_psi = 0.0
                elif abs(jump) > P['blend_min']:
                    self.off_y += jump
                    self.off_psi += float(wrap(epsi_new - epsi_old))
            self.ref = new
        self.off_y = float(np.clip(self.off_y, -bmax, bmax))
        self.off_psi = float(np.clip(self.off_psi, -0.5, 0.5))
        ref = self.ref

        s0, e_y, e_psi = self._errors(ref, x, y, yaw)
        guard = abs(e_psi) > P['guard_epsi'] or abs(e_y) > P['guard_ey']

        # lateral error integral (frozen while the guard is active, dropped after a pose jump)
        if jumped or P['ey_int_ki'] <= 0.0:
            self.i_ey = 0.0
        elif not guard:
            ki = P['ey_int_ki'] if v > P['ey_int_vmin'] else 0.0
            self.i_ey += (ki * (e_y - self.off_y) - self.i_ey / P['ey_int_leak']) * el
            self.i_ey = float(np.clip(self.i_ey, -P['ey_int_max'], P['ey_int_max']))

        # dt stays fixed: the command is the steering one step ahead (X[1,3]), so shrinking dt to fit
        # the local path slowed the steering response and made the car weave into the wall (tested)
        dt = P['dt']
        v_trail, gap = self._trailing_speed(el, ref, s0, v)

        # reference along the horizon: advance by the speed the car can actually reach
        vr = np.zeros(N)
        kr = np.zeros(N)
        vlin = np.zeros(N)
        s_h = np.zeros(N)
        s, vp = s0, max(v, 0.3)
        for k in range(N):
            vr[k] = min(float(np.interp(s, ref['s'], ref['v'])), v_trail)
            kr[k] = float(np.interp(s, ref['s'], ref['kappa']))
            vlin[k] = max(vp, 0.5)
            vp = float(np.clip(vr[k], vp - P['a_dec'] * dt, vp + P['a_max'] * dt))
            s += vp * dt
            s_h[k] = s

        # the controller tracks the blended path: e_y - off; the corridor is on the real e_y
        off_k = self.off_y * np.exp(-dt * np.arange(1, N + 1) / btau) if btau > 0.0 else np.zeros(N)
        bounds = self._corridor(ref, s_h)
        if bounds is not None:
            bounds = (bounds[0] - off_k + self.i_ey, bounds[1] - off_k + self.i_ey)

        x0 = np.array([e_y - self.off_y + self.i_ey, e_psi - self.off_psi, v, d_tau])
        sol = self._build_and_solve(x0, vr, vlin, kr, dt, bounds)
        slack = 0.0
        if sol is None:
            # no QP solution (typically |e_psi| far outside the linearisation): steer back with a
            # Stanley law at low speed instead of decaying the speed to a standstill (tested: the car
            # stayed parked facing backwards with the old fallback)
            steer = float(np.clip(-(e_psi + np.arctan2(P['fallback_k'] * e_y, v + 1.0)),
                                  -P['steer_max'], P['steer_max']))
            speed = float(min(max(0.9 * self.last_speed, P['fallback_speed']), P['guard_speed']))
            status = 'fail'
        else:
            X, U, slack = sol
            steer = float(np.clip(X[1, 3], -P['steer_max'], P['steer_max']))
            if P['speed_ff']:
                a_plan = float(U[0, 1])
                kp = P['kp_acc'] if a_plan > 0.0 else P['kp_brake']
                speed = float(max(v + a_plan / kp, 0.0))
                # loop 함수 내 감속 시 속도 지연 과속 상한은 강민석 수정
                if a_plan < -0.5 and v > vr[0]:  # 강민석
                    speed = min(speed, float(vr[0]))  # 강민석
            else:
                speed = float(max(X[min(int(P['cmd_speed_step']), N), 2], 0.0))
            status = 'ok'
        if gap is not None:
            speed = min(speed, v_trail)
            status += f'+trail(gap={gap:.2f})'
        if P['soft_start_speed'] > 0.0 and self.t_start is not None:
            cap = P['soft_start_speed'] + P['soft_start_acc'] * (now - self.t_start)
            if cap < 15.0 and speed > cap:
                speed = cap
                status += '+soft_start'
        if (P['start_hold'] > 0.0 and self.hold_since is not None and now - self.hold_since < P['start_hold']  # 김도형 — 독립 타이머로 대기 시간 확인
                and (self.t_obs is None or self.t_obs < self.hold_since)):  # 김도형 — 대기 시작 이후 장애물 검출 여부 확인
            speed = 0.0
            status += '+start_hold'
        if guard:
            # stop accelerating, but never brake hard at speed: a 6 -> 1.5 m/s step with full steering
            # spun the car (tested)
            speed = min(speed, max(P['guard_speed'], v))
            status += '+guard'

        msg = AckermannDriveStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_link'
        msg.drive.steering_angle = steer
        msg.drive.speed = speed
        self.drive_pub.publish(msg)
        self.last_steer, self.last_speed, self.last_time = steer, speed, now

        ms = (time.perf_counter() - tic) * 1000.0
        self.compute_ema = 0.8 * self.compute_ema + 0.2 * min(ms / 1000.0, 0.05)
        self.lat_pub.publish(Float32(data=float(ms)))
        self.dbg_pub.publish(String(data=f'{status} e_y={e_y:+.3f} e_psi={e_psi:+.3f} v={v:.2f} '
                                         f'ie={self.i_ey:+.2f} vr0={vr[0]:.2f} k0={kr[0]:+.2f} cmd=({steer:+.3f},{speed:.2f}) '
                                         f'off={self.off_y:+.2f} dt={dt:.3f} slack={slack:.2f} ms={ms:.1f}'))
        if sol is not None:
            self._publish_prediction(ref, s0, X, vlin, dt, off_k)

    # _publish_prediction 함수는 김태연 담당
    def _publish_prediction(self, ref, s0, X, vlin, dt, off_k):
        mk = Marker()
        mk.header.frame_id = 'map'
        mk.header.stamp = self.get_clock().now().to_msg()
        mk.type = Marker.LINE_STRIP
        mk.scale.x = 0.04
        mk.color.a = 1.0
        mk.color.r = 1.0
        mk.color.g = 0.5
        mk.pose.orientation.w = 1.0
        s = s0
        offs = np.concatenate([[self.off_y], off_k])
        for k in range(len(X)):
            xr = float(np.interp(s, ref['s'], ref['xy'][:, 0]))
            yr = float(np.interp(s, ref['s'], ref['xy'][:, 1]))
            pr = float(np.interp(s, ref['s'], ref['psi']))
            ey = X[k, 0] + offs[k] - self.i_ey
            mk.points.append(Point(x=xr - ey * np.sin(pr), y=yr + ey * np.cos(pr), z=0.08))
            if k < len(vlin):
                s += vlin[k] * dt
        self.mrk_pub.publish(mk)


# main 함수는 김태연 담당
def main(args=None):
    rclpy.init(args=args)
    node = LTVMPC()
    ex = MultiThreadedExecutor(num_threads=3)
    ex.add_node(node)
    ex.spin()


if __name__ == '__main__':
    main()
