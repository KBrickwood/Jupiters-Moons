"""Python-controlled, long-running Triton/companion experiment.

Edit only the SETTINGS section below, then restart the Python/Godot run.
Godot is a read-only viewer: it requests successive batches of calculated points,
not changes to any of the simulation parameters.

To generate all results without Godot: python orbit_server.py --offline
To serve Godot: python orbit_server.py  (Godot normally launches this itself)
"""

import csv
import json
from pathlib import Path
import socket
import sys

import numpy as np

from Integrators import (
    MASSES, METHODS, initial_conditions, diagnostics,
    total_energy, total_angular_momentum,
)

# =======================================================================
# SETTINGS: THIS IS THE ONLY PLACE YOU NEED TO CHANGE EXPERIMENT CONTROLS
# =======================================================================

# This reproduces the recent separation/reunion experiment, rather than
# the older v_infinity / start_y / binary_phase=4.7 Godot defaults.
START_DISTANCE = 200.0
BINARY_SEPARATION = 5.0
BINARY_SPEED = 0.015             # CM speed at t=0, NOT speed at infinity
VELOCITY_ANGLE_DEG = 40.0       # relative to +x, counterclockwise
BINARY_PHASE_DEG = -90.0        # Triton starts below the CM
BINARY_SPIN = +1                # +1 anticlockwise, -1 clockwise

IF_NEPTUNE = True               # False = test the isolated binary
IF_BINARY_GRAVITY = True

INTEGRATOR = "RK4"              # "RK4" or "Leapfrog"
SIMULATION_TIME = 30000.0       # 7000 originally; look past t=12000
TIMESTEP = 0.05                 # fixed-step reference setting
STEPS_PER_SAMPLE = 10           # every 10 numerical steps -> one stored frame

# Optional *heuristic* variable timestep, OFF for reproducibility.
# Piecewise min-distance-to-Neptune timestep:
#    R >= FAR_RADIUS -> FAR_STEP
#    R <= NEAR_RADIUS -> NEAR_STEP
#    between -> linear transition
STEP_MODE = "fixed"             # "fixed" or "piecewise"
FAR_RADIUS = 50.0
NEAR_RADIUS = 10.0
FAR_STEP = 0.05
NEAR_STEP = 0.005

# Neptune radius = 1 if one distance unit is Neptune's mean radius.
STOP_ON_COLLISION = True        # Stop if a moon enters Neptune's radius
NEPTUNE_RADIUS = 1.0

# Measurements: switch off any output you don't need.
SAVE_CSV = True
PLOT_SEPARATION = True
PLOT_ORBITAL_ENERGIES = True
PLOT_TOTAL_ENERGY_ERROR = True
PRINT_DIAGNOSTICS = True
PRINT_EVERY_TIME = 500.0

# Godot viewing defaults (sent from Python; no Inspector physics settings).
PLAYBACK_SPEED = 120.0          # simulated time units per real second
PIXELS_PER_UNIT = 2.0
CAMERA_MODE = "neptune"         # "neptune", "binary_cm", "triton"
MAX_TRAIL_POINTS = 5000

# Connection settings; change only if needed.
HOST = "127.0.0.1"
PORT = 5050
BATCH_SIZE = 128

RESULTS_DIR = Path(__file__).resolve().parent / "results"
CSV_FILE = RESULTS_DIR / "triton_long_run.csv"

# =======================================================================


COLUMNS = [
    "time", "triton_x", "triton_y", "companion_x", "companion_y",
    "separation", "separation_rate", "binary_energy",
    "triton_radius", "companion_radius",
    "triton_energy", "companion_energy",
    "triton_eccentricity", "companion_eccentricity",
    "total_energy_error", "total_energy_relative_error",
    "total_angular_momentum_error",
]


def validate_settings():
    if INTEGRATOR not in METHODS:
        raise ValueError(f"INTEGRATOR must be one of {list(METHODS)}")
    if STEP_MODE not in ("fixed", "piecewise"):
        raise ValueError("STEP_MODE must be fixed or piecewise")
    if CAMERA_MODE not in ("neptune", "binary_cm", "triton"):
        raise ValueError("Invalid CAMERA_MODE")
    if SIMULATION_TIME <= 0 or TIMESTEP <= 0 or STEPS_PER_SAMPLE < 1:
        raise ValueError("Time, timestep and sample interval must be positive")
    if BATCH_SIZE < 1 or PRINT_EVERY_TIME <= 0:
        raise ValueError("Invalid batch size or diagnostic interval")
    if STEP_MODE == "piecewise" and not (
        0 < NEAR_RADIUS < FAR_RADIUS and 0 < NEAR_STEP <= FAR_STEP
    ):
        raise ValueError("Require 0 < NEAR_RADIUS < FAR_RADIUS and 0 < NEAR_STEP <= FAR_STEP")
    if INTEGRATOR == "Leapfrog" and STEP_MODE != "fixed":
        print("WARNING: variable-timestep Leapfrog is not generally symplectic.", flush=True)
    if not IF_NEPTUNE and STOP_ON_COLLISION:
        print("Neptune is disabled: collision checking will be skipped.", flush=True)
    if not SAVE_CSV and (PLOT_SEPARATION or PLOT_ORBITAL_ENERGIES or PLOT_TOTAL_ENERGY_ERROR):
        print("Plots are disabled unless SAVE_CSV is True.", flush=True)


def timestep_for(r):
    if STEP_MODE == "fixed" or not IF_NEPTUNE:
        return TIMESTEP
    R = min(np.linalg.norm(r[1]), np.linalg.norm(r[2]))
    if R >= FAR_RADIUS:
        return FAR_STEP
    if R <= NEAR_RADIUS:
        return NEAR_STEP
    return NEAR_STEP + (FAR_STEP - NEAR_STEP) * (R - NEAR_RADIUS) / (FAR_RADIUS - NEAR_RADIUS)


class Experiment:
    def __init__(self):
        self.r, self.v = initial_conditions(
            start_distance=START_DISTANCE,
            binary_separation=BINARY_SEPARATION,
            binary_speed=BINARY_SPEED,
            velocity_angle_deg=VELOCITY_ANGLE_DEG,
            binary_phase_deg=BINARY_PHASE_DEG,
            binary_spin=BINARY_SPIN,
        )
        self.t = 0.0
        self.steps = 0
        self.done = False
        self.reason = ""
        self.e0 = total_energy(self.r, self.v, MASSES, IF_NEPTUNE, IF_BINARY_GRAVITY)
        self.l0 = total_angular_momentum(self.r, self.v, MASSES)
        self.next_print_time = PRINT_EVERY_TIME
        self.min_neptune_distance = min(np.linalg.norm(self.r[1]), np.linalg.norm(self.r[2]))
        self.max_separation = BINARY_SEPARATION
        self.min_separation = BINARY_SEPARATION
        RESULTS_DIR.mkdir(exist_ok=True, parents=True)
        self.file = None
        self.writer = None
        self.saved_rows = 0
        if SAVE_CSV:
            self.file = CSV_FILE.open("w", newline="", encoding="utf-8")
            self.writer = csv.DictWriter(self.file, fieldnames=COLUMNS)
            self.writer.writeheader()
        print("\n=== PYTHON SIMULATION SETTINGS ===", flush=True)
        print(f"Start r_cm=(-{START_DISTANCE}, 0), v_cm={BINARY_SPEED} at {VELOCITY_ANGLE_DEG} degrees", flush=True)
        print(f"Binary separation={BINARY_SEPARATION}, phase={BINARY_PHASE_DEG} degrees, spin={BINARY_SPIN:+d}", flush=True)
        print(f"Neptune={IF_NEPTUNE}; binary gravity={IF_BINARY_GRAVITY}; {INTEGRATOR} / {STEP_MODE}", flush=True)
        print(f"Duration={SIMULATION_TIME}; h={TIMESTEP}; steps/sample={STEPS_PER_SAMPLE}", flush=True)
        print(f"Results folder: {RESULTS_DIR}", flush=True)
        self.record(self.current_data())

    def current_data(self):
        return diagnostics(self.t, self.r, self.v, self.e0, self.l0,
                           MASSES, IF_NEPTUNE, IF_BINARY_GRAVITY)

    def record(self, data):
        self.max_separation = max(self.max_separation, data["separation"])
        self.min_separation = min(self.min_separation, data["separation"])
        self.min_neptune_distance = min(
            self.min_neptune_distance, data["triton_radius"], data["companion_radius"]
        )
        if self.writer is not None:
            self.writer.writerow(data)
            self.saved_rows += 1
            if self.saved_rows % 16 == 0:
                self.file.flush()
        if PRINT_DIAGNOSTICS and self.t >= self.next_print_time:
            print(f"t={self.t:9.2f} | sep={data['separation']:10.3f} | "
                  f"d(sep)/dt={data['separation_rate']:+.5f} | "
                  f"binary E={data['binary_energy']} | "
                  f"Triton E_N={data['triton_energy']} | "
                  f"companion E_N={data['companion_energy']} | "
                  f"total E rel.error={data['total_energy_relative_error']:+.3e}", flush=True)
            self.next_print_time += PRINT_EVERY_TIME

    def sample(self):
        """Return a sample after STEPS_PER_SAMPLE numerical steps, or finish."""
        if self.done:
            return None
        for _ in range(STEPS_PER_SAMPLE):
            remaining = SIMULATION_TIME - self.t
            if remaining <= 1e-10:
                self.done = True
                self.reason = "simulation_time reached"
                break
            h = min(timestep_for(self.r), remaining)
            method = METHODS[INTEGRATOR]
            self.r, self.v = method(self.r, self.v, h, MASSES,
                                    IF_NEPTUNE, IF_BINARY_GRAVITY)
            self.steps += 1
            # Avoid accumulating floating-point roundoff in fixed-step time.
            if STEP_MODE == "fixed" or not IF_NEPTUNE:
                self.t = min(self.steps * TIMESTEP, SIMULATION_TIME)
            else:
                self.t = min(self.t + h, SIMULATION_TIME)
            if not np.isfinite(self.r).all() or not np.isfinite(self.v).all():
                self.done = True
                self.reason = "non-finite state; integration invalid"
                break
            if IF_NEPTUNE and STOP_ON_COLLISION:
                if min(np.linalg.norm(self.r[1]), np.linalg.norm(self.r[2])) <= NEPTUNE_RADIUS:
                    self.done = True
                    self.reason = "Neptune surface collision (model stops)"
                    break
            if SIMULATION_TIME-self.t <= 1e-10:
                self.done = True
                self.reason = "simulation_time reached"
                break
        if not np.isfinite(self.r).all() or not np.isfinite(self.v).all():
            return None
        data = self.current_data()
        self.record(data)
        return data

    def finish(self):
        if self.file is not None:
            self.file.flush()
            self.file.close()
            self.file = None
        print("\n=== RUN SUMMARY ===", flush=True)
        print(f"Stopped at t={self.t:.4f}; reason: {self.reason or 'viewer disconnected'}", flush=True)
        print(f"RK/Leapfrog steps: {self.steps}, saved samples: {self.saved_rows}", flush=True)
        print(f"Binary separation min={self.min_separation:.5f}, max={self.max_separation:.5f}", flush=True)
        print(f"Minimum distance to Neptune: {self.min_neptune_distance:.5f}", flush=True)
        if self.done and SAVE_CSV:
            make_plots()


def make_plots():
    """Create plots at completion; CSV remains available during/after streaming."""
    if not SAVE_CSV or not CSV_FILE.exists():
        return
    if not (PLOT_SEPARATION or PLOT_ORBITAL_ENERGIES or PLOT_TOTAL_ENERGY_ERROR):
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = np.genfromtxt(CSV_FILE, delimiter=",", names=True, dtype=float, ndmin=1)
    t = data["time"]
    if PLOT_SEPARATION:
        fig, ax = plt.subplots(figsize=(11, 5))
        ax.plot(t, data["separation"], lw=1.0, label="Triton-companion separation")
        ax.axhline(BINARY_SEPARATION, ls="--", color="tab:red", label="Initial separation")
        ax.set(xlabel="Nondimensional time", ylabel="Binary separation",
               title="Long-term binary separation")
        ax.grid(alpha=.35)
        ax.legend()
        fig.tight_layout()
        fig.savefig(RESULTS_DIR / "binary_separation.png", dpi=160)
        plt.close(fig)
    if PLOT_ORBITAL_ENERGIES and IF_NEPTUNE:
        fig, ax = plt.subplots(figsize=(11, 5))
        ax.plot(t, data["triton_energy"], lw=1, label="Triton, relative to Neptune")
        ax.plot(t, data["companion_energy"], lw=1, label="Companion, relative to Neptune")
        ax.axhline(0, color="gray", ls="--", lw=.8)
        ax.set(xlabel="Nondimensional time", ylabel="Specific orbital energy",
               title="Neptune-relative orbital energies (instantaneous)")
        ax.grid(alpha=.35)
        ax.legend()
        fig.tight_layout()
        fig.savefig(RESULTS_DIR / "orbital_energies.png", dpi=160)
        plt.close(fig)
    if PLOT_TOTAL_ENERGY_ERROR:
        fig, ax = plt.subplots(figsize=(11, 5))
        ax.plot(t, data["total_energy_relative_error"], lw=.8)
        ax.set(xlabel="Nondimensional time", ylabel="Relative total-energy error",
               title="Numerical energy conservation")
        ax.grid(alpha=.35)
        fig.tight_layout()
        fig.savefig(RESULTS_DIR / "energy_error.png", dpi=160)
        plt.close(fig)
    print(f"Saved plots to {RESULTS_DIR}", flush=True)


def viewer_row(data):
    """Compact viewer-only row. None represents an unavailable diagnostic."""
    return [data[k] for k in (
        "time", "triton_x", "triton_y", "companion_x", "companion_y",
        "separation", "binary_energy", "triton_energy", "companion_energy"
    )]


def run_offline():
    exp = Experiment()
    try:
        while not exp.done:
            exp.sample()
    finally:
        exp.finish()


def serve_client(connection):
    exp = Experiment()
    try:
        header = {
            "type": "config",
            "playback_speed": PLAYBACK_SPEED,
            "pixels_per_unit": PIXELS_PER_UNIT,
            "camera_mode": CAMERA_MODE,
            "max_trail_points": MAX_TRAIL_POINTS,
            "initial_position": [-START_DISTANCE, 0.0],
            "neptune_enabled": IF_NEPTUNE,
        }
        connection.sendall((json.dumps(header) + "\n").encode("utf-8"))
        first_batch = True
        with connection.makefile("rb") as incoming:
            while True:
                line = incoming.readline(128)
                if not line:
                    return
                if line != b"next\n":
                    raise ValueError("Expected viewer request 'next'")
                rows = []
                if first_batch:
                    rows.append(viewer_row(exp.current_data()))
                    first_batch = False
                while len(rows) < BATCH_SIZE and not exp.done:
                    data = exp.sample()
                    if data is not None:
                        rows.append(viewer_row(data))
                msg = {"type": "samples", "rows": rows, "finished": exp.done,
                       "reason": exp.reason}
                connection.sendall((json.dumps(msg, separators=(",", ":"),
                                               allow_nan=False) + "\n").encode("utf-8"))
                if exp.file is not None:
                    exp.file.flush()
                if exp.done:
                    # Let Godot acknowledge the final batch before disconnecting,
                    # so the last frames cannot be mistaken for a dropped server.
                    connection.settimeout(5.0)
                    try:
                        incoming.readline(128)  # viewer sends 'received\n'
                    except socket.timeout:
                        pass
                    return
    finally:
        exp.finish()


def run_server():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((HOST, PORT))
        server.listen(1)
        print(f"Waiting for Godot at {HOST}:{PORT} ...", flush=True)
        while True:
            connection, address = server.accept()
            print(f"Viewer connected: {address}", flush=True)
            with connection:
                connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                try:
                    serve_client(connection)
                except (OSError, ValueError, FloatingPointError) as error:
                    print(f"Viewer session ended: {error}", flush=True)


if __name__ == "__main__":
    validate_settings()
    try:
        if "--offline" in sys.argv:
            run_offline()
        else:
            run_server()
    except KeyboardInterrupt:
        print("\nStopped by user.", flush=True)
