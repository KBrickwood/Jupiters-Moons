"""Single fully coupled planar seven-body simulation (G = M_N = R_N = 1)."""
import numpy as np
import matplotlib.pyplot as plt
from physics import (initial_conditions, Runge_Kutta, adaptive_timestep,
                     total_energy, surface_crossing_fraction)


class Settings:
    # ---------- Incoming binary: capture 4 from the isolated experiment ----------
    binary_speed = 0.10746591743073398
    velocity_angle_deg = -12.366712017558703
    binary_separation = 1.379043870042687  # relative semimajor axis
    binary_eccentricity = 0.212715580877921
    binary_phase_deg = 174.7256443910826
    binary_periapsis_deg = 321.5236036759912
    start_distance = 200.0

    # ---------- Bodies: Neptune, Triton, companion, Ariel, Umbriel, Dione, Rhea ----------
    names = ['Neptune', 'Triton', 'Companion', 'Ariel', 'Umbriel', 'Dione', 'Rhea']
    masses = np.array([1., 2.09e-4, 2.09e-4, 1.222e-5, 1.246e-5, 1.070e-5, 2.253e-5])
    radii = np.array([1., 0.05465, 0.05465, 0.02338, 0.02361, 0.02267, 0.03083])
    primordial_semimajor_axes = np.array([12.72, 17.72, 29.07, 38.84])
    primordial_phases_deg = np.array([0., 90., 180., 270.])
    # Incoming binary has positive CM angular momentum; reflect both binary
    # members to make the incoming encounter retrograde relative to the moons.
    reflect_binary = True

    # ---------- Simulation settings ----------
    if_neptune = True
    if_sun = False
    detect_collisions = True
    simulation_time = 120000.0
    eta = 0.01
    h_max = 2.0
    save_interval = 10.0


settings = Settings()


def initialise_system(cfg):
    r, v = initial_conditions(cfg, cfg.binary_speed, cfg.velocity_angle_deg,
                              cfg.binary_phase_deg)
    if cfg.reflect_binary:
        r[1:, 1] *= -1
        v[1:, 1] *= -1
    a = cfg.primordial_semimajor_axes
    phase = np.deg2rad(cfg.primordial_phases_deg)
    moon_r = a[:, None] * np.column_stack((np.cos(phase), np.sin(phase)))
    moon_v = np.sqrt(cfg.masses[0]/a)[:, None] * np.column_stack((-np.sin(phase), np.cos(phase)))
    return np.vstack((r, moon_r)), np.vstack((v, moon_v))


def simulate(cfg, progress_callback=None, sample_callback=None):
    r, v = initialise_system(cfg)
    masses = cfg.masses
    active = np.ones(7, dtype=bool)
    active[0] = False  # Fixed Neptune still exerts gravity.
    t = 0.0
    steps = 0
    times, positions, velocities, energies, angular_momenta = [], [], [], [], []
    event = None

    def save():
        times.append(t)
        positions.append(r.copy())
        velocities.append(v.copy())
        energies.append(total_energy(r, v, masses, cfg.if_neptune, cfg.if_sun))
        angular_momenta.append(np.sum(masses * (r[:, 0]*v[:, 1] - r[:, 1]*v[:, 0])))
        if sample_callback is not None:
            sample_callback(t, positions[-1], velocities[-1])

    save()
    next_progress = 0.0
    next_save = cfg.save_interval
    while t < cfg.simulation_time:
        h = adaptive_timestep(r, v, masses, active, eta=cfg.eta,
                              h_max=cfg.h_max, if_neptune=cfg.if_neptune)
        h = min(h, cfg.simulation_time-t)
        if not np.isfinite(h) or h <= 0 or t+h == t:
            raise RuntimeError('Invalid timestep')
        previous_r = r.copy()
        r, v = Runge_Kutta(r, v, h, masses, active, cfg.if_neptune, cfg.if_sun)
        t += h
        steps += 1
        if progress_callback is not None and t >= next_progress:
            progress_callback(t, cfg.simulation_time, steps)
            next_progress = t + cfg.simulation_time / 100.0
        if not (np.isfinite(r).all() and np.isfinite(v).all()):
            raise RuntimeError('Non-finite state')
        if cfg.detect_collisions:
            hits = []
            for i in range(7):
                for j in range(i+1, 7):
                    f = surface_crossing_fraction(previous_r[i]-previous_r[j],
                                                  r[i]-r[j], cfg.radii[i]+cfg.radii[j])
                    if f is not None:
                        hits.append((f, i, j))
            if hits:
                f, i, j = min(hits)
                event = f'{cfg.names[i]} / {cfg.names[j]} collision at t ≈ {t-h+f*h:.6f}'
                print(event)
                save()  # endpoint of collision step, not reconstructed impact state
                break
        if t >= next_save or t >= cfg.simulation_time:
            save()
            next_save = t + cfg.save_interval
    E = np.asarray(energies)
    L = np.asarray(angular_momenta)
    print(f'Finished at t = {t:.6f}; integration steps = {steps}; bodies = 7')
    print(f'Max absolute energy change: {np.max(np.abs(E-E[0])):.6e}')
    print(f'Max absolute angular momentum change: {np.max(np.abs(L-L[0])):.6e}')
    for i in (1, 2):
        energy = np.dot(v[i], v[i])/2 - masses[0]/np.linalg.norm(r[i])
        print(f'{cfg.names[i]} final Neptune-relative specific energy: {energy:.6e}')
    return dict(times=np.asarray(times), positions=np.asarray(positions),
                velocities=np.asarray(velocities), energies=E, angular_momenta=L, final_r=r, final_v=v, event=event)


def plot_results(cfg, result):
    positions = result['positions']
    for zoom in (False, True):
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.add_patch(plt.Circle((0, 0), cfg.radii[0], color='blue', label='Neptune'))
        for i in range(1, 7):
            ax.plot(positions[:, i, 0], positions[:, i, 1], label=cfg.names[i], linewidth=1)
        ax.set(xlabel='x (Neptune radii)', ylabel='y (Neptune radii)',
               title='Seven-body simulation' + (' — inner region' if zoom else ''))
        ax.set_aspect('equal')
        if zoom:
            limit = 1.25*max(cfg.primordial_semimajor_axes)
            ax.set(xlim=(-limit, limit), ylim=(-limit, limit))
        ax.grid(); ax.legend(); fig.tight_layout()
    for key, label in [('energies', 'Energy'), ('angular_momenta', 'Angular momentum')]:
        fig, ax = plt.subplots(figsize=(8, 4))
        values = result[key]
        error = np.abs(values-values[0])
        if abs(values[0]) > 1e-14:
            error /= abs(values[0])
            ylabel = 'Absolute relative change'
        else:
            ylabel = 'Absolute change'
        ax.plot(result['times'], error)
        ax.set(xlabel='Time', ylabel=ylabel, title=label + ' diagnostic')
        ax.grid(); fig.tight_layout()


if __name__ == '__main__':
    results = simulate(settings)
    plot_results(settings, results)
    plt.show()
