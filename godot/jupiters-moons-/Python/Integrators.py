"""Simple planar Neptune--Triton--companion system.

Units: G = 1, Neptune mass = 1, Neptune fixed at (0, 0).
The two smaller bodies exert gravity on each other and feel Neptune.
Neptune's response to their gravity is deliberately neglected.
"""

import numpy as np

MASSES = np.array([1.0, 2.09e-4, 2.09e-4], dtype=float)


def initial_conditions(binary_separation=5.0, binary_phase=4.7,
                       start_x=-200.0, start_y=40.0, v_infinity=0.015):
    """Return initial r, v arrays of shape (3, 2): Neptune, Triton, companion.

    Equal-mass binary on an initially circular *internal* orbit.
    The binary centre of mass approaches Neptune with an approximate
    hyperbolic speed, initially pointing in the +x direction.
    """
    if binary_separation <= 0 or v_infinity < 0:
        raise ValueError("Separation must be positive and v_infinity nonnegative.")

    r_cm = np.array([start_x, start_y], dtype=float)
    distance = np.linalg.norm(r_cm)
    if distance == 0:
        raise ValueError("Initial binary centre cannot be at Neptune's position.")

    direction = np.array([np.cos(binary_phase), np.sin(binary_phase)])
    tangent = np.array([-np.sin(binary_phase), np.cos(binary_phase)])

    r = np.array([
        [0.0, 0.0],
        r_cm + binary_separation / 2.0 * direction,
        r_cm - binary_separation / 2.0 * direction,
    ])

    v_approach = np.sqrt(v_infinity**2 + 2.0 * MASSES[0] / distance)
    v_cm = np.array([v_approach, 0.0])
    v_binary = 0.5 * np.sqrt((MASSES[1] + MASSES[2]) / binary_separation)

    v = np.array([
        [0.0, 0.0],
        v_cm + v_binary * tangent,
        v_cm - v_binary * tangent,
    ])

    return r, v


# ---------- Gravitational Acceleration ----------

def acceleration(r, masses=MASSES):
    a = np.zeros_like(r)

    # Neptune (index 0) stays fixed, so only calculate i=1 and i=2.
    for i in range(1, len(masses)):
        for j in range(len(masses)):
            if i == j:
                continue
            difference = r[j] - r[i]
            distance = np.linalg.norm(difference)
            if distance == 0:
                raise ValueError("Two bodies occupy the same position.")
            a[i] += masses[j] * difference / distance**3

    return a


# ---------- Numerical Integrators ----------

def leapfrog_method(r, v, h, masses=MASSES):
    r = r + h / 2.0 * v
    a = acceleration(r, masses)
    v = v + h * a
    r = r + h / 2.0 * v
    return r, v


def rk4_method(r, v, h, masses=MASSES):
    k1_r = v
    k1_v = acceleration(r, masses)

    k2_r = v + h / 2.0 * k1_v
    k2_v = acceleration(r + h / 2.0 * k1_r, masses)

    k3_r = v + h / 2.0 * k2_v
    k3_v = acceleration(r + h / 2.0 * k2_r, masses)

    k4_r = v + h * k3_v
    k4_v = acceleration(r + h * k3_r, masses)

    r = r + h / 6.0 * (k1_r + 2*k2_r + 2*k3_r + k4_r)
    v = v + h / 6.0 * (k1_v + 2*k2_v + 2*k3_v + k4_v)
    return r, v


methods = {"Leapfrog": leapfrog_method, "RK4": rk4_method}


# ---------- Diagnostic ----------

def orbital_energy(r, v, body_index, masses=MASSES):
    """Instantaneous Neptune-relative two-body specific orbital energy.

    Only a reliable capture indicator after the companion moves far away.
    """
    difference = r[body_index] - r[0]
    relative_velocity = v[body_index] - v[0]
    distance = np.linalg.norm(difference)
    return 0.5 * np.dot(relative_velocity, relative_velocity) - masses[0] / distance


# ---------- Offline Simulation (optional) ----------

def simulate_orbit(method, r, v, h, N, masses=MASSES, save_every=10):
    positions = [r.copy()]
    velocities = [v.copy()]
    times = [0.0]

    for i in range(1, N + 1):
        r, v = method(r, v, h, masses)
        if i % save_every == 0 or i == N:
            positions.append(r.copy())
            velocities.append(v.copy())
            times.append(i * h)

    return np.array(times), np.array(positions), np.array(velocities)
