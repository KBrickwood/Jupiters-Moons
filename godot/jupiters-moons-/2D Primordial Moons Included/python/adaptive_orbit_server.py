"""Stream trajectory samples to Godot during adaptive integration."""
import json
import socket
import traceback
from pathlib import Path

import numpy as np

from seven_body_simulation import settings, simulate, initialise_system


def orbital_energy(r, v, body, masses):
    relative_r = r[body] - r[0]
    relative_v = v[body] - v[0]
    return 0.5 * np.dot(relative_v, relative_v) - masses[0] / np.linalg.norm(relative_r)


HOST = "127.0.0.1"
PORT = 5050

VIEW = {
    "playback_speed": 120.0,  # Simulation time units per real second
    "pixels_per_unit": 2.0,
    "camera_mode": "neptune",
    "max_trail_points": 5000,
}


def viewer_row(cfg, t, r, v):
    separation = np.linalg.norm(r[1] - r[2])
    binary_energy = None
    if separation > 0:
        relative_velocity = v[1] - v[2]
        binary_energy = float(
            0.5 * np.dot(relative_velocity, relative_velocity)
            - (cfg.masses[1] + cfg.masses[2]) / separation
        )
    energies = [
        float(orbital_energy(r, v, body, cfg.masses))
        if cfg.if_neptune else None
        for body in (1, 2)
    ]
    return [float(t), *r[1:3].ravel().tolist(), float(separation),
            binary_energy, *energies, *r[3:7].ravel().tolist()]


def send(connection, message):
    line = json.dumps(message, separators=(",", ":"), allow_nan=False)
    connection.sendall((line + "\n").encode("ascii"))


def serve_client(connection, cfg):
    connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    r0, v0 = initialise_system(cfg)
    # Deliver the initial state together with the configuration, before integrating.
    send(connection, {"type": "config", **VIEW, "initial_row": viewer_row(cfg, 0.0, r0, v0)})
    print("Initial trajectory sample sent", flush=True)
    def report_progress(t, duration, steps):
        send(connection, {"type": "progress", "time": t,
                          "duration": duration, "steps": steps})
        print(f"Computing: {100*t/duration:.1f}% | t = {t:.1f} | steps = {steps}", flush=True)

    def stream_sample(t, r, v):
        if t > 0.0:  # Initial state already sent with config.
            send(connection, {"type": "samples", "rows": [viewer_row(cfg, t, r, v)]})

    result = simulate(cfg, progress_callback=report_progress,
                      sample_callback=stream_sample)
    reason = result["event"] or "Simulation complete"
    send(connection, {"type": "samples", "rows": [], "finished": True, "reason": reason})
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
        except Exception as error:
            traceback.print_exc()
            Path(__file__).with_name("server_error.log").write_text(traceback.format_exc(), encoding="utf-8")
            send(connection, {"type": "error", "message": str(error)})
            raise


if __name__ == "__main__":
    main()
