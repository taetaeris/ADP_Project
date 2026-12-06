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
from f110_msgs.msg import WpntArray
from geometry_msgs.msg import Point, PoseStamped
from nav_msgs.msg import Odometry
from std_msgs.msg import Float32, String
from visualization_msgs.msg import Marker


def yaw_from_quat(q):
    return np.arctan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def wrap(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


class LTVMPC(Node):
    NX, NU = 4, 2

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
            'a_dec': 8.6,
            'delay': 0.04,           # compute + actuation delay compensated by forward prediction [s]
            'q_ey': 40.0,
            'q_epsi': 8.0,
            'q_v': 2.0,
            'q_terminal': 3.0,       # terminal state weight multiplier
            'r_delta_ff': 1.0,       # (delta - delta_r)^2, keeps the steering near the feed-forward
            'r_omega': 0.3,
            'r_a': 0.02,
            'cmd_speed_step': 2,     # predicted step whose speed is sent as command
        }
        for k, v in p.items():
            self.declare_parameter(k, v)
        self.P = {k: self.get_parameter(k).value for k in p}

        self.pose = None
        self.speed = 0.0
        self.delta = 0.0
        self.last_steer = 0.0
        self.last_speed = 0.0
        self.last_time = None
        self._ref_new = None
        self.ref = None

        q = QoSProfile(depth=10)
        q1 = QoSProfile(depth=1)
        # subscriptions in their own group on a multi-threaded executor so a slow cycle never makes
        # the controller work on a stale pose (lesson from the MPPI tests)
        self.cb_subs = ReentrantCallbackGroup()
        self.cb_timer = MutuallyExclusiveCallbackGroup()
        self.create_subscription(PoseStamped, '/car_state/pose', self.pose_cb, q1, callback_group=self.cb_subs)
        self.create_subscription(Odometry, '/car_state/odom', self.odom_cb, q1, callback_group=self.cb_subs)
        self.create_subscription(WpntArray, '/local_waypoints', self.ref_cb, q1, callback_group=self.cb_subs)
        self.drive_pub = self.create_publisher(AckermannDriveStamped, '/drive', q)
        self.lat_pub = self.create_publisher(Float32, '/ltv_mpc/latency', q)
        self.dbg_pub = self.create_publisher(String, '/ltv_mpc/debug', q)
        self.mrk_pub = self.create_publisher(Marker, '/ltv_mpc/prediction', q)
        self.create_timer(1.0 / self.P['rate_hz'], self.loop, callback_group=self.cb_timer)
        self.get_logger().info(f'LTV-MPC started (N={self.P["N"]}, dt={self.P["dt"]})')

    # ---------------- callbacks ----------------
    def pose_cb(self, msg):
        self.pose = (msg.pose.position.x, msg.pose.position.y, yaw_from_quat(msg.pose.orientation))

    def odom_cb(self, msg):
        self.speed = float(msg.twist.twist.linear.x)

    def ref_cb(self, msg):
        if len(msg.wpnts) < 3:
            return
        xy = np.array([[w.x_m, w.y_m] for w in msg.wpnts])
        seg = np.hypot(*np.diff(xy, axis=0).T)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        psi = np.unwrap(np.array([w.psi_rad for w in msg.wpnts]))
        kap = np.array([w.kappa_radpm for w in msg.wpnts])
        v = np.array([w.vx_mps for w in msg.wpnts])
        self._ref_new = {'xy': xy, 's': s, 'psi': psi, 'kappa': kap, 'v': v}

    # ---------------- helpers ----------------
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

    def _build_and_solve(self, x0, vr, vlin, kr):
        """Assemble the QP (OSQP form 0.5 z'Pz + q'z, l <= Az <= u) and solve it."""
        P_, nx, nu = self.P, self.NX, self.NU
        N, dt, L = int(P_['N']), P_['dt'], P_['wheelbase']
        nX, nU = nx * (N + 1), nu * N
        nz = nX + nU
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

        # bounds: steering angle on predicted states, steering rate and acceleration on inputs
        Ain = sp.eye(nz, format='csc')
        lo = np.full(nz, -np.inf)
        hi = np.full(nz, np.inf)
        for k in range(1, N + 1):
            lo[nx * k + 3], hi[nx * k + 3] = -P_['steer_max'], P_['steer_max']
            lo[nx * k + 2] = 0.0
        a_acc = np.where(vlin > P_['v_switch'], P_['a_max'] * P_['v_switch'] / np.maximum(vlin, 1e-3), P_['a_max'])
        for k in range(N):
            o = nX + nu * k
            lo[o], hi[o] = -P_['sv_max'], P_['sv_max']
            lo[o + 1], hi[o + 1] = -P_['a_dec'], a_acc[k]

        A = sp.vstack([Aeq, Ain], format='csc')
        l = np.concatenate([leq, lo])
        u = np.concatenate([leq, hi])
        solver = osqp.OSQP()
        solver.setup(Pm, qv, A, l, u, verbose=False, warm_start=True, polish=False,
                     eps_abs=1e-4, eps_rel=1e-4, max_iter=4000)
        res = solver.solve()
        ok = res.info.status in ('solved', 'solved inaccurate')
        if not ok or res.x is None:
            return None
        return res.x[:nX].reshape(N + 1, nx), res.x[nX:].reshape(N, nu)

    # ---------------- main loop ----------------
    def loop(self):
        P = self.P
        if self._ref_new is not None:
            self.ref = self._ref_new
        if self.pose is None or self.ref is None:
            return
        tic = time.perf_counter()
        now = time.time()
        if self.last_time is not None:
            el = now - self.last_time
            self.delta += float(np.clip(self.last_steer - self.delta, -P['sv_max'] * el, P['sv_max'] * el))
        ref = self.ref
        L, dt, N = P['wheelbase'], P['dt'], int(P['N'])

        # compensate the delay: predict where the car will be when the command takes effect
        x, y, yaw = self.pose
        v = max(self.speed, 0.0)
        tau = P['delay']
        d_tau = self.delta + float(np.clip(self.last_steer - self.delta, -P['sv_max'] * tau, P['sv_max'] * tau))
        x += v * np.cos(yaw) * tau
        y += v * np.sin(yaw) * tau
        yaw += v * np.tan(d_tau) / L * tau

        s0, e_y = self._project(ref, x, y)
        psi_r = float(np.interp(s0, ref['s'], ref['psi']))
        e_psi = float(wrap(yaw - psi_r))

        # reference along the horizon: advance by the speed the car can actually reach
        vr = np.zeros(N)
        kr = np.zeros(N)
        vlin = np.zeros(N)
        s, vp = s0, max(v, 0.3)
        for k in range(N):
            vr[k] = float(np.interp(s, ref['s'], ref['v']))
            kr[k] = float(np.interp(s, ref['s'], ref['kappa']))
            vlin[k] = max(vp, 0.5)
            vp = float(np.clip(vr[k], vp - P['a_dec'] * dt, vp + P['a_max'] * dt))
            s += vp * dt

        x0 = np.array([e_y, e_psi, v, d_tau])
        sol = self._build_and_solve(x0, vr, vlin, kr)
        if sol is None:
            steer = self.last_steer
            speed = 0.9 * self.last_speed
            status = 'fail'
        else:
            X, U = sol
            steer = float(np.clip(X[1, 3], -P['steer_max'], P['steer_max']))
            speed = float(max(X[min(int(P['cmd_speed_step']), N), 2], 0.0))
            status = 'ok'

        msg = AckermannDriveStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_link'
        msg.drive.steering_angle = steer
        msg.drive.speed = speed
        self.drive_pub.publish(msg)
        self.last_steer, self.last_speed, self.last_time = steer, speed, now

        ms = (time.perf_counter() - tic) * 1000.0
        self.lat_pub.publish(Float32(data=float(ms)))
        self.dbg_pub.publish(String(data=f'{status} e_y={e_y:+.3f} e_psi={e_psi:+.3f} v={v:.2f} '
                                         f'vr0={vr[0]:.2f} k0={kr[0]:+.2f} cmd=({steer:+.3f},{speed:.2f}) ms={ms:.1f}'))
        if sol is not None:
            self._publish_prediction(ref, s0, X, vlin)

    def _publish_prediction(self, ref, s0, X, vlin):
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
        for k in range(len(X)):
            xr = float(np.interp(s, ref['s'], ref['xy'][:, 0]))
            yr = float(np.interp(s, ref['s'], ref['xy'][:, 1]))
            pr = float(np.interp(s, ref['s'], ref['psi']))
            mk.points.append(Point(x=xr - X[k, 0] * np.sin(pr), y=yr + X[k, 0] * np.cos(pr), z=0.08))
            if k < len(vlin):
                s += vlin[k] * self.P['dt']
        self.mrk_pub.publish(mk)


def main(args=None):
    rclpy.init(args=args)
    node = LTVMPC()
    ex = MultiThreadedExecutor(num_threads=3)
    ex.add_node(node)
    ex.spin()


if __name__ == '__main__':
    main()
