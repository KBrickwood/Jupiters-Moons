"""Run one simulation and display all selected diagnostics."""
import numpy as np
import matplotlib.pyplot as plt
from physics import (initial_conditions, adaptive_timestep, Runge_Kutta,
                     surface_crossing_fraction, total_energy)


class Settings:
    # ---------- Initial Conditions ----------
    masses = np.array([1.0, 2.09e-4, 2.09e-4])
    binary_separation = 1.5
    binary_phase_deg = -90  # Companion-to-Triton vector, anticlockwise from +x
    start_distance = 200.0
    binary_speed = 0.1005
    velocity_angle_deg = 5

    # ---------- Simulation Settings ----------
    if_neptune = True
    if_sun = False
    detect_collisions = True
    neptune_radius = 1.0
    simulation_time = 1200000
    adaptive_timestepping = True
    single_eta = 0.001
    single_h_max = 2.0
    fixed_h = 0.1
    save_every = 10

    # ---------- Measurements ----------
    measure_binary_separation = True
    measure_orbital_energy = True
    measure_numerical_error = True
    measure_angular_momentum = True
    energy_check_every = 100
    angular_momentum_check_every = 100
    print_NumericalERROR_measurements = False


settings = Settings()


# ---------- Simulation ----------

def angular_momentum(r, v, body, masses):

    # Position relative to Neptune
    x, y = r[body] - r[0]

    # Velocity relative to Neptune
    vx, vy = v[body] - v[0]

    # z-component of angular momentum
    return masses[body] * (x*vy - y*vx)

def orbital_energy(r, v, body, masses):

    # Distance from Neptune
    distance = np.linalg.norm(r[body] - r[0])

    # Velocity relative to Neptune
    relative_velocity = v[body] - v[0]

    speed_squared = np.dot(
        relative_velocity,
        relative_velocity
    )

    # Specific orbital energy
    return (
        0.5 * speed_squared
        - masses[0] / distance
    )

def simulate(cfg, speed, angle_deg, phase_deg, *, sample_callback=None):
    masses = cfg.masses
    r, v = initial_conditions(cfg, speed, angle_deg, phase_deg)
    active = np.array([False, True, True])
    collision_times = np.full(3, np.inf)
    body_names = {1: "Triton", 2: "Companion"}
    duration = cfg.simulation_time
    adaptive = cfg.adaptive_timestepping
    eta = cfg.single_eta
    h_max = cfg.single_h_max
    h_fixed = cfg.fixed_h
    t = 0.0
    step_count = 0
    timestep_times, timestep_values = [], []
    positions, velocities, times = [r.copy()], [v.copy()], [0.0]
    energy_times, energy_values = [], []
    angular_momentum_times, L_triton_values, L_companion_values = [], [], []
    initial_energy = initial_L_total = None
    if cfg.measure_numerical_error:
        initial_energy = total_energy(r, v, masses, cfg.if_neptune, cfg.if_sun)
        energy_times, energy_values = [0.0], [initial_energy]
    if cfg.measure_angular_momentum:
        L_triton_values = [angular_momentum(r, v, 1, masses)]
        L_companion_values = [angular_momentum(r, v, 2, masses)]
        initial_L_total = L_triton_values[0] + L_companion_values[0]
        angular_momentum_times = [0.0]

    # Optional live viewer: send the initial state before taking any steps.
    if sample_callback is not None:
        sample_callback(t, positions[-1], velocities[-1], collision_times)

    while t < duration:
        current_time = t
        h = adaptive_timestep(r, v, masses, active, eta=eta, h_max=h_max, if_neptune=cfg.if_neptune) if adaptive else h_fixed
        step = min(h, duration - current_time)
        if not np.isfinite(step) or current_time + step <= current_time:
            raise RuntimeError("Invalid timestep; check for very close encounters")
        previous_r = r.copy()
        r, v = Runge_Kutta(r, v, step, masses, active, cfg.if_neptune, cfg.if_sun)
        t = current_time + step
        step_count += 1
        final_step = t >= duration
        timestep_times.append(current_time)
        timestep_values.append(step)
        collision_this_step = False
        if cfg.detect_collisions and cfg.if_neptune:
            for body in (1, 2):
                if not active[body]:
                    continue
                fraction = surface_crossing_fraction(previous_r[body], r[body], cfg.neptune_radius)
                if fraction is not None:
                    collision_this_step = True
                    collision_times[body] = current_time + fraction * step
                    hit = previous_r[body] + fraction * (r[body] - previous_r[body])
                    r[body] = cfg.neptune_radius * hit / np.linalg.norm(hit)
                    v[body] = 0.0
                    active[body] = False
                    print(f"COLLISION: {body_names[body]} hit Neptune at t ≈ {collision_times[body]:.5f}")
        if step_count % cfg.save_every == 0 or final_step or collision_this_step:
            positions.append(r.copy())
            velocities.append(v.copy())
            times.append(t)
            if sample_callback is not None:
                sample_callback(t, positions[-1], velocities[-1], collision_times)
        if not np.any(np.isfinite(collision_times[1:])):
            if cfg.measure_numerical_error and (step_count % cfg.energy_check_every == 0 or final_step):
                energy_values.append(total_energy(r, v, masses, cfg.if_neptune, cfg.if_sun))
                energy_times.append(t)
            if cfg.measure_angular_momentum and (step_count % cfg.angular_momentum_check_every == 0 or final_step):
                L_triton_values.append(angular_momentum(r, v, 1, masses))
                L_companion_values.append(angular_momentum(r, v, 2, masses))
                angular_momentum_times.append(t)
        if cfg.detect_collisions and cfg.if_neptune and not np.any(active[1:]):
            print(f"Both moons collided. Simulation stopped at t = {t:.5f}")
            break
    return dict(positions=positions, velocities=velocities, times=times,
                active=active, collision_times=collision_times, step_count=step_count,
                timestep_times=timestep_times, timestep_values=timestep_values,
                initial_energy=initial_energy, energy_times=energy_times, energy_values=energy_values,
                initial_L_total=initial_L_total, angular_momentum_times=angular_momentum_times,
                L_triton_values=L_triton_values, L_companion_values=L_companion_values)


# ---------- Experiment-specific plots ----------

def plot_timestep(result):
    step_count = result["step_count"]
    timestep_times = result["timestep_times"]
    timestep_values = result["timestep_values"]

    print(f"Integration steps: {step_count}")
    print(f"Minimum timestep: {min(timestep_values):.6g}")
    print(f"Maximum timestep: {max(timestep_values):.6g}")

    plt.figure(figsize=(9, 4))
    plt.plot(timestep_times, timestep_values)
    plt.xlabel("Time")
    plt.ylabel("Timestep h")
    plt.title("Timestep over time")
    plt.grid()


def plot_trajectories(cfg, result):
    positions = np.asarray(result["positions"])
    velocities = np.asarray(result["velocities"])
    times = np.asarray(result["times"])
    collision_times = result["collision_times"]

    positions = np.array(positions)
    velocities = np.array(velocities)
    times = np.array(times)

    # Do not draw a collided moon as a stationary body on its later trajectory.
    plot_positions = positions.copy()
    for body in (1, 2):
        plot_positions[times > collision_times[body], body] = np.nan


    # ---------- Plot Trajectories ----------

    plt.figure(figsize=(8, 8))

    plt.plot(
        plot_positions[:, 1, 0],
        plot_positions[:, 1, 1],
        label="Triton"
    )

    plt.plot(
        plot_positions[:, 2, 0],
        plot_positions[:, 2, 1],
        label="Companion"
    )

    plt.scatter(
        0, 0,
        s=200,
        color="blue",
        label="Neptune"
    )

    plt.xlabel("x")
    plt.ylabel("y")

    if cfg.if_neptune:
        plt.title("Binary Exchange - Neptune Enabled")
    else:
        plt.title("Isolated Binary - Neptune Disabled")

    plt.axis("equal")
    plt.grid()
    plt.legend()


def plot_binary_separation(cfg, result):
    positions = np.asarray(result["positions"])
    times = np.asarray(result["times"])
    collision_times = result["collision_times"]

    # ---------- Binary Separation ----------

    if cfg.measure_binary_separation:

        separation = np.linalg.norm(
            positions[:, 1] - positions[:, 2],
            axis=1
        )
        # Binary separation stops being meaningful after either moon collides.
        separation[times > min(collision_times[1:])] = np.nan

        plt.figure(figsize=(8, 5))

        plt.plot(
            times,
            separation,
            label="Binary separation"
        )

        plt.axhline(
            cfg.binary_separation,
            color="red",
            linestyle="--",
            label="Initial separation"
        )

        plt.xlabel("Time")
        plt.ylabel("Separation")
        plt.title("Binary Separation Over Time")
        plt.grid()
        plt.legend()


        print("\n--- Binary Separation ---")
        print("Initial separation:", separation[0])
        print("Final recorded separation:", separation[np.isfinite(separation)][-1])
        print(
            "Maximum separation deviation:",
            np.nanmax(np.abs(separation - cfg.binary_separation))
        )


def plot_orbital_energy(cfg, result):
    positions = np.asarray(result["positions"])
    velocities = np.asarray(result["velocities"])
    times = np.asarray(result["times"])
    collision_times = result["collision_times"]
    active = result["active"]

    # ---------- Orbital Energy ----------

    if cfg.measure_orbital_energy and cfg.if_neptune:

        # Calculate orbital energy at every saved time
        E_triton = np.array([
            orbital_energy(positions[i], velocities[i], 1, cfg.masses)
            for i in range(len(times))
        ])

        E_companion = np.array([
            orbital_energy(positions[i], velocities[i], 2, cfg.masses)
            for i in range(len(times))
        ])

        # No Neptune-relative orbital energy is assigned after a moon collides.
        E_triton[times > collision_times[1]] = np.nan
        E_companion[times > collision_times[2]] = np.nan

        # ---------- Plot Orbital Energy ----------

        plt.figure(figsize=(9, 5))

        plt.plot(
            times,
            E_triton,
            label="Triton"
        )

        plt.plot(
            times,
            E_companion,
            label="Companion"
        )

        plt.axhline(
            0,
            color="red",
            linestyle="--"
        )

        plt.xlabel("Time")
        plt.ylabel("Specific Orbital Energy")
        plt.title("Orbital Energy Relative to Neptune")

        plt.grid()
        plt.legend()


        # ---------- Current Binding Classification ----------

        if not active[1]:
            print("Triton collided with Neptune (not captured)")
        elif E_triton[-1] < 0:
            print("Triton is currently energetically bound to Neptune")
        else:
            print("Triton is currently energetically unbound")

        if not active[2]:
            print("Companion collided with Neptune (not captured)")
        elif E_companion[-1] < 0:
            print("Companion is currently energetically bound to Neptune")
        else:
            print("Companion is currently energetically unbound")

    elif cfg.measure_orbital_energy and not cfg.if_neptune:

        print(
            "\nNeptune is disabled: "
            "Neptune-relative orbital energy measurement skipped."
        )


def plot_energy_error(cfg, result):
    energy_times = result["energy_times"]
    energy_values = result["energy_values"]
    initial_energy = result["initial_energy"]

    # Conservation diagnostics include only the pre-collision measurements.
    # Removing a body is not a conservative continuation of the original model.

    # ---------- Numerical Error Measurement ----------


    if cfg.measure_numerical_error:

        energy_times = np.array(energy_times)
        energy_values = np.array(energy_values)

        # Signed relative energy error
        relative_error = (
            (energy_values - initial_energy)
            / abs(initial_energy)
        )

        # Absolute relative energy error
        absolute_error = np.abs(relative_error)

        # ---------- Plot Energy Error ----------

        plt.figure(figsize=(9, 5))

        plt.plot(
            energy_times,
            absolute_error,
            label="Relative energy error"
        )

        plt.xlabel("Time")
        plt.ylabel("Absolute Relative Energy Error")
        plt.title("Total Energy Conservation Error")

        plt.grid()
        plt.legend()


        # ---------- Print Measurements ----------
    
        if cfg.print_NumericalERROR_measurements:

            print("\n--- Numerical Error ---")
    
            print("Initial total energy:", initial_energy)
            print("Final total energy:", energy_values[-1])
    
            print(
                "Final relative energy error:",
                absolute_error[-1]
            )
    
            print(
                "Maximum relative energy error:",
                np.max(absolute_error)
            )


def plot_angular_momentum(cfg, result):
    angular_momentum_times = result["angular_momentum_times"]
    L_triton_values = result["L_triton_values"]
    L_companion_values = result["L_companion_values"]
    initial_L_total = result["initial_L_total"]

    # ---------- Angular Momentum Measurements ----------

    if cfg.measure_angular_momentum:

        angular_momentum_times = np.array(angular_momentum_times)

        L_triton_values = np.array(L_triton_values)
        L_companion_values = np.array(L_companion_values)

        # Total angular momentum of both moons
        L_total_values = (
            L_triton_values + L_companion_values
        )

        # ---------- Plot Angular Momentum ----------

        plt.figure(figsize=(9, 5))

        plt.plot(
            angular_momentum_times,
            L_triton_values,
            label="Triton"
        )

        plt.plot(
            angular_momentum_times,
            L_companion_values,
            label="Companion"
        )

        plt.plot(
            angular_momentum_times,
            L_total_values,
            label="Total Angular Momentum",
            color="black",
            linestyle="--"
        )

        plt.xlabel("Time")
        plt.ylabel("Angular Momentum (z-component)")
        plt.title("Angular Momentum Over Time")

        plt.grid()
        plt.legend()


        # ---------- Angular Momentum Conservation Error ----------

        # Absolute change from the initial total
        L_error = np.abs(
            L_total_values - initial_L_total
        )

        # Use relative error when initial angular momentum is nonzero
        if abs(initial_L_total) > 1e-14:

            relative_L_error = (
                L_error / abs(initial_L_total)
            )

            error_to_plot = relative_L_error
            error_label = "Absolute Relative Angular Momentum Error"

        else:

            # Relative error would be undefined for zero initial L
            error_to_plot = L_error
            error_label = "Absolute Angular Momentum Error"

        # ---------- Plot Angular Momentum Error ----------

        plt.figure(figsize=(9, 5))

        plt.plot(
            angular_momentum_times,
            error_to_plot,
            label="Angular momentum error"
        )

        plt.xlabel("Time")
        plt.ylabel(error_label)
        plt.title("Total Angular Momentum Conservation Error")

        plt.grid()
        plt.legend()


        # ---------- Print Measurements ----------

        print("\n--- Angular Momentum Conservation ---")

        print("Initial total angular momentum:", initial_L_total)
        print("Final total angular momentum:", L_total_values[-1])

        print(
            "Maximum angular momentum error:",
            np.max(error_to_plot)
        )


def plot_single(cfg, result):
    plot_timestep(result)
    plot_trajectories(cfg, result)
    plot_binary_separation(cfg, result)
    plot_orbital_energy(cfg, result)
    plot_energy_error(cfg, result)
    plot_angular_momentum(cfg, result)

# ---------- Run experiment ----------

def run_single_simulation(cfg):
    result = simulate(cfg, cfg.binary_speed, cfg.velocity_angle_deg,
                      cfg.binary_phase_deg)
    plot_single(cfg, result)
    return result


if __name__ == '__main__':
    results = run_single_simulation(settings)
    plt.show()
