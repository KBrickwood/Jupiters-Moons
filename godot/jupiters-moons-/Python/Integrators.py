"""Planar Neptune--Triton--companion dynamics.

Nondimensional units: G = 1, Neptune mass = 1.
Neptune is held fixed at the origin, whether its gravity is enabled or not.
Array rows are: 0 Neptune, 1 Triton, 2 companion.
"""

import numpy as np

MASSES = np.array([1.0, 2.09e-4, 2.09e-4], dtype=float)


def initial_conditions(start_distance=200.0, binary_separation=5.0,
                       binary_speed=0.015, velocity_angle_deg=40.0,
                       binary_phase_deg=-90.0, binary_spin=+1,
                       masses=MASSES):
    """Construct two individually moving moons from the initial binary CM state.

    binary_speed is the CM speed AT THE START, NOT the asymptotic v_infinity.
    binary_phase is the angle from CM to Triton, measured from +x.
    binary_spin = +1 for anticlockwise internal binary motion, -1 for clockwise.
    """
    if start_distance <= 0 or binary_separation <= 0 or binary_speed < 0:
        raise ValueError("start_distance/separation must be positive; speed nonnegative")
    if binary_spin not in (-1, +1):
        raise ValueError("binary_spin must be +1 or -1")

    r_cm = np.array([-start_distance, 0.0])
    theta = np.deg2rad(velocity_angle_deg)
    phi = np.deg2rad(binary_phase_deg)
    radial = np.array([np.cos(phi), np.sin(phi)])
    tangent = np.array([-np.sin(phi), np.cos(phi)])

    r = np.array([
        [0.0, 0.0],
        r_cm + 0.5 * binary_separation * radial,
        r_cm - 0.5 * binary_separation * radial,
    ], dtype=float)

    v_cm = binary_speed * np.array([np.cos(theta), np.sin(theta)])
    # For the current equal-mass binary, each moon has half the relative speed.
    if not np.isclose(masses[1], masses[2]):
        raise ValueError("These circular-binary initial conditions require equal moon masses")
    u = 0.5 * np.sqrt((masses[1] + masses[2]) / binary_separation)
    v = np.array([
        [0.0, 0.0],
        v_cm + binary_spin * u * tangent,
        v_cm - binary_spin * u * tangent,
    ], dtype=float)
    return r, v


def acceleration(r, masses=MASSES, if_neptune=True, if_binary_gravity=True):
    """Newtonian acceleration of each moon; Neptune does not move."""
    a = np.zeros_like(r)
    for i in (1, 2):
        for j in (0, 1, 2):
            if i == j:
                continue
            if j == 0 and not if_neptune:
                continue
            if j != 0 and not if_binary_gravity:
                continue
            difference = r[j] - r[i]
            d = np.linalg.norm(difference)
            if d == 0:
                raise ValueError("Collision/singularity: two bodies coincide")
            a[i] += masses[j] * difference / d**3
    return a


def rk4_method(r, v, h, masses=MASSES, if_neptune=True, if_binary_gravity=True):
    """Classical fixed-step RK4 (also accepts a manually chosen step length)."""
    kwargs = dict(masses=masses, if_neptune=if_neptune,
                  if_binary_gravity=if_binary_gravity)
    k1r, k1v = v, acceleration(r, **kwargs)
    k2r = v + (h / 2) * k1v
    k2v = acceleration(r + (h / 2) * k1r, **kwargs)
    k3r = v + (h / 2) * k2v
    k3v = acceleration(r + (h / 2) * k2r, **kwargs)
    k4r = v + h * k3v
    k4v = acceleration(r + h * k3r, **kwargs)
    return (r + h * (k1r + 2*k2r + 2*k3r + k4r)/6,
            v + h * (k1v + 2*k2v + 2*k3v + k4v)/6)


def leapfrog_method(r, v, h, masses=MASSES, if_neptune=True,
                    if_binary_gravity=True):
    """Drift-kick-drift Leapfrog; symplectic only with fixed h."""
    half_position = r + (h/2) * v
    a = acceleration(half_position, masses, if_neptune, if_binary_gravity)
    new_velocity = v + h * a
    return half_position + (h/2) * new_velocity, new_velocity


METHODS = {"RK4": rk4_method, "Leapfrog": leapfrog_method}


def binary_specific_energy(r, v, masses=MASSES):
    dr, dv = r[1] - r[2], v[1] - v[2]
    return 0.5 * np.dot(dv, dv) - (masses[1] + masses[2]) / np.linalg.norm(dr)


def orbital_energy(r, v, body_index, masses=MASSES):
    """Instantaneous Neptune-relative specific energy; not a permanent-capture test."""
    dr = r[body_index] - r[0]
    dv = v[body_index] - v[0]
    return 0.5 * np.dot(dv, dv) - masses[0] / np.linalg.norm(dr)


def eccentricity(r, v, body_index, masses=MASSES):
    """Neptune-relative osculating eccentricity; may evolve in a three-body system."""
    dr = r[body_index] - r[0]
    dv = v[body_index] - v[0]
    d = np.linalg.norm(dr)
    mu = masses[0]
    e_vector = ((np.dot(dv,dv) - mu/d)*dr - np.dot(dr,dv)*dv)/mu
    return float(np.linalg.norm(e_vector))


def total_energy(r, v, masses=MASSES, if_neptune=True,
                 if_binary_gravity=True):
    """Conserved total energy for the chosen fixed-primary model (if no collisions)."""
    kinetic = 0.5 * np.sum(masses[1:, None] * v[1:]**2)
    potential = 0.0
    if if_neptune:
        for i in (1, 2):
            potential -= masses[0] * masses[i] / np.linalg.norm(r[i]-r[0])
    if if_binary_gravity:
        potential -= masses[1] * masses[2] / np.linalg.norm(r[1]-r[2])
    return float(kinetic + potential)


def total_angular_momentum(r, v, masses=MASSES):
    """Angular momentum around the stationary Neptune origin."""
    return float(sum(masses[i]*(r[i,0]*v[i,1]-r[i,1]*v[i,0])
                     for i in (1,2)))


def diagnostics(t, r, v, initial_energy, initial_momentum,
                masses=MASSES, if_neptune=True, if_binary_gravity=True):
    dr, dv = r[1]-r[2], v[1]-v[2]
    sep = float(np.linalg.norm(dr))
    radial_speed = float(np.dot(dr,dv)/sep)
    rad_t = float(np.linalg.norm(r[1]-r[0]))
    rad_c = float(np.linalg.norm(r[2]-r[0]))
    E = total_energy(r,v,masses,if_neptune,if_binary_gravity)
    J = total_angular_momentum(r,v,masses)
    return {
        "time": float(t),
        "triton_x": float(r[1,0]), "triton_y": float(r[1,1]),
        "companion_x": float(r[2,0]), "companion_y": float(r[2,1]),
        "separation": sep, "separation_rate": radial_speed,
        "binary_energy": float(binary_specific_energy(r,v,masses)) if if_binary_gravity else None,
        "triton_radius": rad_t, "companion_radius": rad_c,
        "triton_energy": float(orbital_energy(r,v,1,masses)) if if_neptune else None,
        "companion_energy": float(orbital_energy(r,v,2,masses)) if if_neptune else None,
        "triton_eccentricity": float(eccentricity(r,v,1,masses)) if if_neptune else None,
        "companion_eccentricity": float(eccentricity(r,v,2,masses)) if if_neptune else None,
        "total_energy_error": E-initial_energy,
        "total_energy_relative_error": (E-initial_energy)/max(abs(initial_energy),1e-30),
        "total_angular_momentum_error": J-initial_momentum,
    }
