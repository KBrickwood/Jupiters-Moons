extends Node2D

# Attach this to the root Main Node2D.
# The scene must contain a child Node2D named OrbitPlot, with OrbitPlot.gd.
# Experiment settings are defined in python/seven_body_simulation.py.
# Only the Python executable path is configured here (if needed).

@export var python_executable: String = "python3" if OS.get_name() != "Windows" else "python"
var python_pid: int = -1


func _ready() -> void:
	var script_path: String = ProjectSettings.globalize_path("res://2D Plot/python/adaptive_orbit_server.py")
	if not FileAccess.file_exists(script_path):
		push_error("Missing python/adaptive_orbit_server.py. Copy the supplied python folder into your project.")
		return

	# No --physics flags from Godot: Python is the source of truth.
	python_pid = OS.create_process(python_executable, PackedStringArray([script_path]))
	if python_pid <= 0:
		push_error("Could not launch Python. Check python_executable and your Python installation.")
	else:
		print("[Godot] Started Python simulation PID ", python_pid)
		print("[Godot] Model settings are in python/seven_body_simulation.py")


func _exit_tree() -> void:
	if python_pid > 0 and OS.is_process_running(python_pid):
		OS.kill(python_pid)
