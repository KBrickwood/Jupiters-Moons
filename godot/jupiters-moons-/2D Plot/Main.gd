extends Node2D

# Attach to the same Main node as your previous Jupiter project.
# Main must have a child Node2D named OrbitPlot.

@export_group("Python")
@export var python_executable: String = "python"

@export_group("Binary initial conditions")
@export_range(0.5, 100.0, 0.5) var binary_separation: float = 5.0
@export_range(0.0, 6.2831853, 0.01) var binary_phase: float = 4.7
@export var start_x: float = -200.0
@export var start_y: float = 40.0
@export_range(0.0, 2.0, 0.001) var v_infinity: float = 0.015

@export_group("Numerical integration")
@export_enum("Leapfrog", "RK4") var integrator: String = "Leapfrog"
@export_range(0.001, 1.0, 0.001) var timestep: float = 0.05
@export_range(1, 1000, 1) var steps_per_sample: int = 20

@export_group("Display")
@export_range(0.0, 5000.0, 1.0) var playback_speed: float = 100.0
@export_range(0.05, 20.0, 0.05) var plot_scale: float = 2.0

var python_pid: int = -1


func _ready() -> void:
	$OrbitPlot.playback_speed = playback_speed
	$OrbitPlot.pixels_per_unit = plot_scale

	var script_path: String = ProjectSettings.globalize_path("res://python/orbit_server.py")
	var arguments := PackedStringArray([
		script_path,
		"--binary-separation", str(binary_separation),
		"--binary-phase", str(binary_phase),
		"--start-x", str(start_x),
		"--start-y", str(start_y),
		"--v-infinity", str(v_infinity),
		"--method", integrator,
		"--timestep", str(timestep),
		"--steps-per-sample", str(steps_per_sample)
	])

	python_pid = OS.create_process(python_executable, arguments)
	if python_pid == -1:
		push_error("Could not launch Python. Check python_executable and the python/ folder.")


func _exit_tree() -> void:
	if python_pid > 0 and OS.is_process_running(python_pid):
		OS.kill(python_pid)
