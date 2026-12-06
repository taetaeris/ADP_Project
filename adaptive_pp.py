"""Speed-based Adaptive Pure Pursuit from the Berlin offline experiment."""
import math


def lookahead(speed_mps):
    """Return lookahead in metres for forward speed in m/s."""
    return max(0.45, min(1.30, 0.25 + 0.28 * speed_mps))


def steering_angle(path, x, y, yaw, speed_mps):
    """Return steering in radians; None means no path (caller must handle it).

    path is an ordered sequence of (x, y) pairs in the same metre-based
    frame as the vehicle pose. yaw is in radians.
    """
    if len(path) == 0:
        return None
    distance = lookahead(speed_mps)
    i = min(range(len(path)), key=lambda k: math.hypot(path[k][0]-x, path[k][1]-y))
    a, b = next((p for p in path[i+1:] if math.hypot(p[0]-x, p[1]-y) >= distance), path[-1])
    a -= x
    b -= y
    steer = math.atan(0.33*2*(-math.sin(yaw)*a+math.cos(yaw)*b)/max(a*a+b*b, 1e-10))
    return max(-0.42, min(0.42, steer))
