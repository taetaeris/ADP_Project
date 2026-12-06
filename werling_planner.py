"""Simulation-only Frenet lattice prototype. Python 3, no dependencies.
Inputs: closed reference centerline [(x,y), ...], state in Frenet coordinates,
stationary obstacles [(x,y,radius), ...]. All lengths in metres.
"""
import bisect
import math
from itertools import product


class Reference:
    def __init__(self, points):
        self.points = [tuple(p) for p in points]
        if len(self.points) > 1 and self.points[0] == self.points[-1]:
            self.points.pop()
        if len(self.points) < 3:
            raise ValueError('Reference requires at least three points')
        self.points.append(self.points[0])
        self.lengths = [0.0]
        for a, b in zip(self.points, self.points[1:]):
            length = math.dist(a, b)
            if not math.isfinite(length) or length <= 1e-8:
                raise ValueError('Reference has invalid or duplicate consecutive points')
            self.lengths.append(self.lengths[-1] + length)

    def xy(self, s, d):
        s %= self.lengths[-1]
        i = bisect.bisect_right(self.lengths, s) - 1
        a, b = self.points[i:i+2]
        length = self.lengths[i+1] - self.lengths[i]
        ux, uy = (b[0]-a[0])/length, (b[1]-a[1])/length
        travel = s - self.lengths[i]
        return a[0]+ux*travel-uy*d, a[1]+uy*travel+ux*d


def lateral(d, v, a, target, t, horizon):
    # Quintic, with zero lateral velocity and acceleration at horizon.
    u = t / horizon
    b, c = v*horizon, a*horizon*horizon/2
    delta = target-d
    k3, k4, k5 = 10*delta-6*b-3*c, -15*delta+8*b+3*c, 6*delta-3*b-c
    value = d+b*u+c*u*u+k3*u**3+k4*u**4+k5*u**5
    jerk = (6*k3+24*k4*u+60*k5*u*u)/horizon**3
    return value, jerk


def distance_to_segment(x, y, a, b):
    dx, dy = b[0]-a[0], b[1]-a[1]
    norm = dx*dx + dy*dy
    u = max(0.0, min(1.0, ((x-a[0])*dx+(y-a[1])*dy)/norm)) if norm else 0.0
    return math.hypot(x-a[0]-u*dx, y-a[1]-u*dy)


def plan(reference, s, d, longitudinal_speed, obstacles, *,
         left_limit, right_limit, vehicle_radius, lateral_speed=0.0,
         lateral_accel=0.0, horizons=(1.0, 1.5, 2.0), sample_dt=0.05, valid=lambda x,y: True):
    """Return [(x,y), ...] or None (no candidate: caller must command stop).

    Limits are nonnegative offsets from reference to track edges. This
    prototype uses constant limits and prescribed longitudinal speed.
    """
    inputs = (s,d,longitudinal_speed,left_limit,right_limit,vehicle_radius,
              lateral_speed,lateral_accel,sample_dt,*horizons)
    if not all(map(math.isfinite, inputs)) or min(left_limit,right_limit,vehicle_radius,sample_dt) <= 0 or any(t <= 0 for t in horizons):
        raise ValueError('Invalid input')
    obstacles = list(obstacles)
    if any(not all(map(math.isfinite, (x,y,r))) or r < 0 for x,y,r in obstacles):
        raise ValueError('Invalid obstacle')
    low, high = vehicle_radius-right_limit, left_limit-vehicle_radius
    if longitudinal_speed <= 0 or not low <= d <= high:
        return None
    targets = sorted({low+(high-low)*i/8 for i in range(9)} | {d} | ({0.0} if low <= 0 <= high else set()))
    best, best_cost = None, math.inf
    for horizon, target in product(horizons, targets):
        n = max(1, math.ceil(horizon/sample_dt))
        dt = horizon/n
        path, cost = [], 2.0*target*target
        for i in range(n+1):
            t = i*dt
            offset, jerk = lateral(d,lateral_speed,lateral_accel,target,t,horizon)
            if offset < low-1e-9 or offset > high+1e-9:
                break
            point = reference.xy(s+longitudinal_speed*t, offset)
            if not valid(*point): break
            previous = path[-1] if path else point
            if any(distance_to_segment(x,y,previous,point) <= r+vehicle_radius for x,y,r in obstacles):
                break
            path.append(point)
            cost += dt*(0.07*jerk*jerk+0.15*offset*offset+0.04)
        if len(path) == n+1 and cost < best_cost:
            best, best_cost = path, cost
    return best


def self_test():
    ref = Reference([(0,0),(10,0),(10,10),(0,10)])
    options = dict(left_limit=1.2,right_limit=1.2,vehicle_radius=0.15)
    straight = plan(ref,0,0,3,[],**options)
    assert straight and all(abs(y) < 1e-8 for _,y in straight)
    obstacle = [(3.0,0,0.24)]
    avoid = plan(ref,0,0,3,obstacle,**options)
    assert avoid and max(abs(y) for _,y in avoid) > 0.39
    assert all(distance_to_segment(3,0,a,b) > 0.39 for a,b in zip(avoid,avoid[1:]))
    assert plan(ref,0,0,3,[(0,0,1)],**options) is None
    assert plan(ref,0,0,0,[],**options) is None
    assert ref.xy(0.5,0) == ref.xy(40.5,0)
    print('PASS: straight, avoidance, blocked, stopped, closed-loop wrap')


if __name__ == '__main__':
    self_test()
