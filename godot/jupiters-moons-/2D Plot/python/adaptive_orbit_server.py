"""Compute a single trajectory and send its timestamped samples to Godot."""
import json
import socket

import numpy as np

from single_simulation import orbital_energy, settings, simulate


HOST = "127.0.0.1"
PORT = 5050
BATCH_SIZE = 128

VIEW = {
    "playback_speed": 120.0,  # Simulation time units per real second
    "pixels_per_unit": 2.0,
    "camera_mode": "neptune",
    "max_trail_points": 5000,
}


def viewer_rows(cfg, result):
    collision_times = result["collision_times"]
    total_binary_mass = cfg.masses[1] + cfg.masses[2]

    for t, r, v in zip(result["times"], result["positions"], result["velocities"]):
        separation = np.linalg.norm(r[1] - r[2])
        binary_energy = None
        if t < min(collision_times[1:]) and separation > 0:
            relative_velocity = v[1] - v[2]
            binary_energy = float(
                0.5 * np.dot(relative_velocity, relative_velocity)
                - total_binary_mass / separation
            )

        energies = [
            float(orbital_energy(r, v, body, cfg.masses))
            if cfg.if_neptune and t < collision_times[body] else None
            for body in (1, 2)
        ]
        yield [float(t), *r[1:].ravel().tolist(), float(separation),
               binary_energy, *energies]


def send(connection, message):
    line = json.dumps(message, separators=(",", ":"), allow_nan=False)
    connection.sendall((line + "\n").encode("ascii"))


def serve_client(connection, cfg):
    send(connection, {"type": "config", **VIEW})
    result = simulate(cfg, cfg.binary_speed, cfg.velocity_angle_deg, cfg.binary_phase_deg)
    rows = []
    for row in viewer_rows(cfg, result):
        rows.append(row)
        if len(rows) == BATCH_SIZE:
            send(connection, {"type": "samples", "rows": rows})
            rows = []

    reason = "Both moons collided" if not result["active"][1:].any() else "Simulation complete"
    send(connection, {"type": "samples", "rows": rows, "finished": True, "reason": reason})
    connection.settimeout(10.0)
    with connection.makefile("rb") as incoming:
        incoming.readline(32)  # Godot acknowledges receipt of the final batch.


def main():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((HOST, PORT))
        server.listen(1)
        print(f"Waiting for Godot at {HOST}:{PORT}", flush=True)
        connection, _ = server.accept()
    with connection:
        try:
            serve_client(connection, settings)
        except (ValueError, RuntimeError, FloatingPointError) as error:
            send(connection, {"type": "error", "message": str(error)})
            raise


if __name__ == "__main__":
    main()
