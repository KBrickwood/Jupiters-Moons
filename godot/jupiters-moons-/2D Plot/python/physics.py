import numpy as np

def initial_conditions(cfg, speed, angle_deg, phase_deg, *,
                       eccentricity=0.0, periapsis_deg=0.0):
    """Set the binary state from its semimajor axis and orbital orientation.

    Phase and periapsis are measured anticlockwise from +x. Phase gives the
    direction from the companion to Triton at the start of the simulation.
    """
    if not 0 <= eccentricity < 1:
        raise ValueError('Binary eccentricity must satisfy 0 <= e < 1')

    angle = np.deg2rad(angle_deg)
    phase = np.deg2rad(phase_deg)
    r_cm = np.array([-cfg.start_distance, 0.0])

    # Use exact components along the coordinate axes.
    cardinal = {0: (1.0, 0.0), 90: (0.0, 1.0),
                180: (-1.0, 0.0), 270: (0.0, -1.0)}
    
    c, s = cardinal.get(phase_deg % 360, (np.cos(phase), np.sin(phase)))
    radial_direction = np.array([c, s])
    tangential_direction = np.array([-s, c])
    semimajor_axis = cfg.binary_separation
    binary_mass = cfg.masses[1] + cfg.masses[2]

    if eccentricity == 0:
        offset = (semimajor_axis / 2) * radial_direction
        internal_v = 0.5 * np.sqrt(binary_mass / semimajor_axis) * tangential_direction
    else:
        true_anomaly = np.deg2rad(phase_deg - periapsis_deg)
        semilatus_rectum = semimajor_axis * (1 - eccentricity**2)
        separation_factor = 1 + eccentricity * np.cos(true_anomaly)
        offset = (semilatus_rectum / (2 * separation_factor)) * radial_direction
        internal_v = 0.5 * np.sqrt(binary_mass / semilatus_rectum) * (
            eccentricity * np.sin(true_anomaly) * radial_direction
            + separation_factor * tangential_direction
        )

    v_cm = speed * np.array([np.cos(angle), np.sin(angle)])

    r = np.array([[0.0, 0.0], r_cm + offset, r_cm - offset])
    v = np.array([[0.0, 0.0], v_cm + internal_v, v_cm - internal_v])
    return r, v


def surface_crossing_fraction(start, end, radius):
    """First intersection of the straight step chord with Neptune's surface."""
    delta = end - start
    a = np.dot(delta, delta)
    b = 2 * np.dot(start, delta)
    c = np.dot(start, start) - radius**2

    if c <= 0:
        return 0.0
    if a == 0:
        return None

    discriminant = b*b - 4*a*c
    if discriminant < 0:
        return None

    root = np.sqrt(discriminant)
    crossings = [f for f in ((-b-root)/(2*a), (-b+root)/(2*a))
                 if 0 <= f <= 1]
    return min(crossings) if crossings else None


# ---------- Solar Perturbations (fixed Sun at Neptune's perihelion) ----------

sun_mass = 19420.0
sun_position = np.array([180548.0, 0.0])


def solar_acceleration(r):
    difference = sun_position - r
    return sun_mass * (
        difference / np.linalg.norm(difference)**3
        - sun_position / np.linalg.norm(sun_position)**3
    )


def solar_potential(r):
    # Potential per unit mass, including the indirect term.
    # Subtract a constant so that the potential is zero at Neptune.
    R = np.linalg.norm(sun_position)
    return sun_mass * (
        1.0 / R - 1.0 / np.linalg.norm(sun_position - r)
        + np.dot(sun_position, r) / R**3
    )


# ---------- Gravitational Acceleration ----------

def acceleration(r, masses, active, if_neptune, if_sun=False):

    a = np.zeros_like(r)

    # Neptune stays fixed
    for i in range(1, 3):

        if not active[i]:
            continue

        for j in range(3):

            if i == j or (j != 0 and not active[j]):
                continue

            # Disable Neptune's gravity if requested
            if j == 0 and not if_neptune:
                continue

            difference = r[j] - r[i]

            a[i] += (
                masses[j] * difference
                / np.linalg.norm(difference)**3
            )

        if if_sun:
            a[i] += solar_acceleration(r[i])

    return a


# ---------- Runge Kutta ----------

def derivatives(w, masses, active, if_neptune, if_sun=False):

    r = w[:3]
    v = w[3:]

    a = acceleration(r, masses, active, if_neptune, if_sun)

    return np.concatenate((v, a))


def Runge_Kutta(r, v, h, masses, active, if_neptune, if_sun=True):

    w = np.concatenate((r, v))

    k1 = h * derivatives(w, masses, active, if_neptune, if_sun)
    k2 = h * derivatives(w + 0.5*k1, masses, active, if_neptune, if_sun)
    k3 = h * derivatives(w + 0.5*k2, masses, active, if_neptune, if_sun)
    k4 = h * derivatives(w + k3, masses, active, if_neptune, if_sun)

    w = w + (k1 + 2*k2 + 2*k3 + k4)/6

    return w[:3], w[3:]


# ---------- Adaptive Timestep ----------

def adaptive_timestep(r, v, masses, active,
                      eta=0.001, h_max=2.0, *, if_neptune=True):

    shortest_timescale = np.inf

    for i in range(3):
        for j in range(i + 1, 3):

            # Ignore moons which have collided with Neptune.
            if (i != 0 and not active[i]) or (j != 0 and not active[j]):
                continue

            if not if_neptune and (i == 0 or j == 0):
                continue

            distance = np.linalg.norm(r[i] - r[j])
            speed = np.linalg.norm(v[i] - v[j])

            tau_grav = np.sqrt(
                distance**3 / (masses[i] + masses[j])
            )

            tau_fly = distance / speed if speed > 0 else np.inf

            shortest_timescale = min(
                shortest_timescale, tau_grav, tau_fly
            )

    return min(h_max, eta * shortest_timescale)


# ---------- Total Mechanical Energy ----------

def total_energy(r, v, masses, if_neptune, if_sun=False):

    # Kinetic energy of Triton and companion
    kinetic = (
        0.5 * masses[1] * np.dot(v[1], v[1])
        + 0.5 * masses[2] * np.dot(v[2], v[2])
    )

    # Gravitational potential energy of binary
    binary_distance = np.linalg.norm(r[1] - r[2])

    potential = (
        -masses[1] * masses[2] / binary_distance
    )

    # Include Neptune's potential when enabled
    if if_neptune:

        triton_distance = np.linalg.norm(r[1])
        companion_distance = np.linalg.norm(r[2])

        potential += (
            -masses[0] * masses[1] / triton_distance
            -masses[0] * masses[2] / companion_distance
        )

    if if_sun:
        potential += sum(masses[i] * solar_potential(r[i]) for i in (1, 2))

    return kinetic + potential
