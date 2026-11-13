"""Stream the Neptune binary encounter from Python to Godot.

Godot sends a line containing: next
Python sends one JSON array per line, with 128 rows:
    [[time, triton_x, triton_y, companion_x, companion_y], ...]

Neptune remains stationary at (0, 0). Each connection restarts the simulation.
"""

import argparse
import json
import socket
import numpy as np

from Integrators import initial_conditions, methods, MASSES

HOST = "127.0.0.1"
PORT = 5050
BATCH_SIZE = 128


def serve_client(connection, args):
    r, v = initial_conditions(
        binary_separation=args.binary_separation,
        binary_phase=args.binary_phase,
        start_x=args.start_x,
        start_y=args.start_y,
        v_infinity=args.v_infinity,
    )
    method = methods[args.method]
    step = 0
    first_batch = True

    with connection.makefile("rb") as incoming:
        while True:
            line = incoming.readline(1024)
            if not line:
                return
            if line != b"next\n":
                raise ValueError("Expected 'next' followed by newline")

            samples = []
            if first_batch:
                samples.append([0.0, *r[1].tolist(), *r[2].tolist()])
                first_batch = False

            while len(samples) < BATCH_SIZE:
                for _ in range(args.steps_per_sample):
                    r, v = method(r, v, args.timestep, MASSES)
                    step += 1

                if not np.isfinite(r).all() or not np.isfinite(v).all():
                    raise ValueError("Non-finite position or velocity")
                samples.append([
                    step * args.timestep,
                    float(r[1, 0]), float(r[1, 1]),
                    float(r[2, 0]), float(r[2, 1]),
                ])

            payload = json.dumps(samples, allow_nan=False, separators=(",", ":"))
            connection.sendall((payload + "\n").encode("utf-8"))


def main():
    parser = argparse.ArgumentParser(description="Live Neptune binary simulation")
    parser.add_argument("--method", choices=list(methods), default="Leapfrog")
    parser.add_argument("--timestep", type=float, default=0.05)
    parser.add_argument("--steps-per-sample", type=int, default=20)
    parser.add_argument("--binary-separation", type=float, default=5.0)
    parser.add_argument("--binary-phase", type=float, default=4.7)
    parser.add_argument("--start-x", type=float, default=-200.0)
    parser.add_argument("--start-y", type=float, default=40.0)
    parser.add_argument("--v-infinity", type=float, default=0.015)
    args = parser.parse_args()

    if args.timestep <= 0 or args.steps_per_sample < 1:
        parser.error("Timestep and steps per sample must be positive")
    if args.binary_separation <= 0 or args.v_infinity < 0:
        parser.error("Invalid binary separation or v_infinity")

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((HOST, PORT))
        server.listen(1)
        print(f"Waiting for Godot at {HOST}:{PORT}", flush=True)
        print(f"Integrator: {args.method}; step: {args.timestep}", flush=True)

        while True:
            connection, address = server.accept()
            with connection:
                connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                print(f"Godot connected: {address}", flush=True)
                try:
                    serve_client(connection, args)
                except (OSError, ValueError, FloatingPointError) as error:
                    print(f"Session ended: {error}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Simulation stopped")
