# Triton long-term binary experiment (Python → Godot)

This is a replacement for the uploaded `Integrators(5).py`, `orbit_server(5).py`, `Main(4).gd` and `OrbitPlot(2).gd`.

**All experiment parameters live in Python.** The Godot viewer never sends changes to the model. It only requests additional computed positions by sending `next` over localhost. Playback speed, zoom and camera can also be adjusted locally without changing the simulation.

## Files and installation

Copy these into your existing Godot project, **replacing the previous versions**:

```text
YourGodotProject/
├── Main.gd                  # attach to root Node2D called Main
├── OrbitPlot.gd             # attach to child Node2D called OrbitPlot
└── python/
    ├── Integrators.py
    └── orbit_server.py      # edit Python SETTINGS at the top
```

The scene should contain a root `Main` Node2D and a child `OrbitPlot` Node2D. `Main.gd` starts `python/orbit_server.py` automatically, and `OrbitPlot.gd` connects to it on `127.0.0.1:5050`. The viewer retries the connection during Python startup.

Install Python dependencies in the Python environment used by Godot:

```bash
python -m pip install numpy matplotlib
```

If Godot cannot find Python, change the `python_executable` property on the Main node to the path for your Python executable. **Do not change the physics in Godot.**

## Change the experiment in Python

Open **`python/orbit_server.py`** and edit the block labelled `SETTINGS` at the top:

```python
START_DISTANCE = 200.0
BINARY_SEPARATION = 5.0
BINARY_SPEED = 0.015
VELOCITY_ANGLE_DEG = 40.0
BINARY_PHASE_DEG = -90.0
BINARY_SPIN = +1
IF_NEPTUNE = True
INTEGRATOR = "RK4"
SIMULATION_TIME = 30000.0
TIMESTEP = 0.05
STEPS_PER_SAMPLE = 10
```

The reference initial state is the **recent separation/reunion experiment**: Triton begins below the binary's centre of mass at `(-200, 0)`, the companion begins above, and their centre of mass travels at initial speed `0.015` at `40°` above +x. This is *not* the older script's `v_infinity` convention. The binary's internal orbit is initially circular (for equal masses) and anticlockwise.

`IF_NEPTUNE = False` disables Neptune's gravity and is useful for checking that the isolated binary stays at separation 5. `IF_BINARY_GRAVITY = False` disables mutual moon–moon gravity. Set either to `True` to restore that interaction.

For long-term evolution, `SIMULATION_TIME` is the **total simulated time**; `TIMESTEP` is the RK4 numerical step size; `STEPS_PER_SAMPLE` controls how often states are transmitted and recorded.

`STEP_MODE = "fixed"` reproduces the original timestep. Optionally set `STEP_MODE = "piecewise"` and adjust `FAR_RADIUS`, `NEAR_RADIUS`, `FAR_STEP`, and `NEAR_STEP` to try your distance-based heuristic. That method is **not** a numerical error controller, and state-dependent steps destroy the usual fixed-step symplectic property of Leapfrog.

By default, the model stops when a moon reaches Neptune's radius (`STOP_ON_COLLISION = True`, `NEPTUNE_RADIUS = 1.0`). With Neptune radius chosen as the characteristic length scale, one unit is 24,622 km. This is a fixed-primary, planar, Newtonian model; no tides, collisions between the moons, or three-dimensional motion are simulated.

**Restart the running Godot scene after editing Python settings.** The physics settings are fixed at the start of each run; they are not intended for live modification.

## See the long-term behaviour in Godot

Run the scene as before. Godot shows both trajectories, the current separation, binary relative energy and the two Neptune-relative energies. Press:

- `Space`: pause/unpause the viewer
- `↑ / ↓`: speed up/slow down playback
- `+ / -`: zoom
- `C`: switch between Neptune, binary-CM and Triton camera views

These keys only change the **view**. The Python settings are authoritative for the physical experiment.

Godot requests data only as needed, so stopping the scene part-way through stops the live computation. To calculate the full long-term trajectory *without watching it*, use offline mode below.

## Run the full long-term experiment without Godot

From the `python` folder:

```bash
python orbit_server.py --offline
```

It runs until `SIMULATION_TIME` or a collision event, and creates files in `python/results/`:

```text
triton_long_run.csv     # time, positions, energies, separation, etc.
binary_separation.png   # long-term separation plot
orbital_energies.png    # each moon's Neptune-relative energy
energy_error.png        # total mechanical-energy conservation check
```

The `SAVE_CSV` and `PLOT_*` flags at the top of `orbit_server.py` control recording and plot creation. During Godot streaming, the CSV is progressively written; summary plots are created when the run reaches its end.

If you want to watch a completed result in Godot later, this version does not replay a saved CSV; it simulates fresh points during playback. The saved CSV is intended for detailed offline analysis.

## How to interpret the result

The most interesting observable is **not just how close the moons are**, but whether they remain gravitationally bound *to one another*. The CSV includes:

- `separation`: instantaneous moon–moon distance
- `separation_rate`: whether that distance is currently increasing or decreasing
- `binary_energy`: relative specific two-body energy of the moons (not conserved under Neptune's tides)
- `triton_energy` and `companion_energy`: instantaneous Neptune-relative specific two-body energies
- `total_energy_relative_error`: accuracy diagnostic for the whole fixed-Neptune mechanical model
- `triton_radius` and `companion_radius`: distances from Neptune
- `triton_eccentricity` and `companion_eccentricity`: Neptune-relative osculating eccentricities

A late small separation may be a flyby rather than a reconstituted binary. Likewise, negative Neptune-relative orbital energies do **not** demonstrate new capture, because the reference state begins with both bodies bound to Neptune in the approximate two-body sense.

A valuable next numerical check is to repeat the same run with `TIMESTEP = 0.025` and compare the plots and energy errors. Very close encounters can also demand a better integrator than fixed-step RK4.

## Troubleshooting

- If Godot says it received invalid server data, **close any old Python server** still using port 5050. The previous `orbit_server(5).py` speaks a different JSON format.
- If Godot says it cannot launch Python, change the `python_executable` property on the `Main` node to a working Python interpreter with NumPy and Matplotlib installed.
- If you start a second Godot scene while the previous server is still running, port 5050 may be occupied. Stop the earlier scene/process first.
- Godot itself was not executable in the file-building environment, so the Python simulation and TCP protocol have been tested here, but **please test the Godot scripts in your Godot 4 project**.
