"""Five-state rear-axle kinematics."""
import math
import numpy as np


def integrate(state, control, dt, wheelbase):
    z = np.asarray(state, dtype=np.float64)
    a, omega = np.asarray(control, dtype=np.float64)

    def derivative(s):
        _, _, heading, speed, steering = s
        return np.array([speed * math.cos(heading), speed * math.sin(heading),
                         speed * math.tan(steering) / wheelbase, a, omega])

    k1 = derivative(z)
    k2 = derivative(z + dt * k1 / 2)
    k3 = derivative(z + dt * k2 / 2)
    k4 = derivative(z + dt * k3)
    return z + dt * (k1 + 2*k2 + 2*k3 + k4) / 6


def physical_action(state, action, config):
    q = np.asarray(action, dtype=np.float64)
    if q.shape != (2,) or not np.all(np.isfinite(q)):
        raise ValueError('Action must contain two finite numbers')
    q = np.clip(q, -1., 1.)
    v, steering = state[3:5]
    dt = config.control_dt
    low = np.array([max(-config.acceleration_max,(config.v_min-v)/dt),
                    max(-config.omega_max,(-config.steering_max-steering)/dt)])
    high = np.array([min(config.acceleration_max,(config.v_max-v)/dt),
                     min(config.omega_max,(config.steering_max-steering)/dt)])
    if np.any(low > high + 1e-9):
        raise ValueError('State already violates actuator bounds')
    nominal = q * [config.acceleration_max, config.omega_max]
    return np.clip(nominal, low, high)
