extends Node2D

# Read-only Godot viewer for the Python Neptune seven-body simulation.
# Python owns ALL physics, numerical and initial-condition settings.
# Playback starts as soon as timestamped trajectory samples arrive.

const HOST: String = "127.0.0.1"
const PORT: int = 5050
const MAX_READ_BYTES: int = 65536
const MAX_MESSAGE_BYTES: int = 262144
const CONNECTION_RETRY_SECONDS: float = 0.6
const CONNECTION_TIMEOUT_SECONDS: float = 30.0

var peer: StreamPeerTCP = StreamPeerTCP.new()
var received_text: String = ""

# Each sample: [time, Vector2(Triton), Vector2(Companion), separation, E_binary, E_T, E_C, Array of four primordial positions]
var samples: Array = []
var sample_index: int = 0
var last_tick_usec: int = 0
var finished: bool = false
var finish_reason: String = ""
var connected_once: bool = false
var failed: bool = false
var connect_elapsed: float = 0.0
var retry_elapsed: float = 0.0

var playing: bool = true
var playback_time: float = 0.0
var playback_speed: float = 120.0
var pixels_per_unit: float = 2.0
var max_trail_points: int = 5000
var camera_mode: String = "neptune"
var triton_position: Vector2 = Vector2.ZERO
var companion_position: Vector2 = Vector2.ZERO
var current_separation: float = 0.0
var binary_energy: Variant = null
var triton_energy: Variant = null
var companion_energy: Variant = null
var triton_trail: Array[Vector2] = []
var companion_trail: Array[Vector2] = []
const PRIMORDIAL_NAMES = ["Ariel", "Umbriel", "Dione", "Rhea"]
const PRIMORDIAL_COLOURS = [Color(0.75, 0.65, 1.0), Color(0.35, 0.85, 1.0), Color(1.0, 0.45, 0.55), Color(0.95, 0.9, 0.4)]
var primordial_positions: Array[Vector2] = [Vector2.ZERO, Vector2.ZERO, Vector2.ZERO, Vector2.ZERO]
var primordial_trails: Array = []
var status_text: String = "Starting Python..."


func _ready() -> void:
	for i in range(4):
		var trail: Array[Vector2] = []
		primordial_trails.append(trail)
	# Retry startup connection because Godot may start before Python opens port 5050.
	attempt_connect()


func attempt_connect() -> void:
	if failed or connected_once:
		return
	peer.disconnect_from_host()
	peer = StreamPeerTCP.new()
	var err: Error = peer.connect_to_host(HOST, PORT)
	if err != OK:
		status_text = "Waiting for Python server..."
	else:
		status_text = "Connecting to Python..."


func fail_connection(message: String) -> void:
	failed = true
	status_text = message
	peer.disconnect_from_host()
	push_error(message)


func consume_line(line: String) -> void:
	var decoded: Variant = JSON.parse_string(line)
	if not decoded is Dictionary:
		fail_connection("Invalid JSON object from Python")
		return

	var kind: String = str(decoded.get("type", ""))
	if kind == "config":
		playback_speed = float(decoded.get("playback_speed", 120.0))
		pixels_per_unit = float(decoded.get("pixels_per_unit", 2.0))
		camera_mode = str(decoded.get("camera_mode", "neptune"))
		max_trail_points = maxi(100, int(decoded.get("max_trail_points", 5000)))
		status_text = "Waiting for first trajectory sample..."
		return

	if kind == "progress":
		var current: float = float(decoded.get("time", 0.0))
		var duration: float = float(decoded.get("duration", 1.0))
		var steps: int = int(decoded.get("steps", 0))
		status_text = "Computing: %.1f%% | t = %.1f / %.1f | steps = %d" % [100.0 * current / maxf(duration, 0.000001), current, duration, steps]
		return

	if kind == "error":
		fail_connection(str(decoded.get("message", "Python simulation failed")))
		return

	if kind != "samples":
		fail_connection("Unknown Python message type")
		return

	var rows: Variant = decoded.get("rows", null)
	if not rows is Array:
		fail_connection("Expected rows array")
		return

	for row in rows:
		if not row is Array or row.size() != 17:
			fail_connection("Expected 17 values per sample")
			return
		var t: float = float(row[0])
		var triton: Vector2 = Vector2(float(row[1]), float(row[2]))
		var companion: Vector2 = Vector2(float(row[3]), float(row[4]))
		if not is_finite(t) or not triton.is_finite() or not companion.is_finite():
			fail_connection("Non-finite position or time")
			return
		if not samples.is_empty() and t <= float(samples[-1][0]):
			fail_connection("Sample times are not increasing")
			return
		var moons: Array[Vector2] = []
		for i in range(4):
			var position: Vector2 = Vector2(float(row[9 + 2*i]), float(row[10 + 2*i]))
			if not position.is_finite():
				fail_connection("Non-finite primordial moon position")
				return
			moons.append(position)
		samples.append([t, triton, companion, float(row[5]), row[6], row[7], row[8], moons])

	finished = bool(decoded.get("finished", false))
	if finished:
		finish_reason = str(decoded.get("reason", "Simulation complete"))
		# Receipt acknowledgement only: no Python physics controls are sent.
		peer.put_data("received\n".to_utf8_buffer())



func read_stream() -> void:
	var available: int = peer.get_available_bytes()
	if available > 0:
		var result: Array = peer.get_partial_data(mini(available, MAX_READ_BYTES))
		if result[0] != OK:
			fail_connection("Failed to read from Python")
			return
		var bytes: PackedByteArray = result[1]
		received_text += bytes.get_string_from_utf8()

	while true:
		var newline: int = received_text.find("\n")
		if newline == -1:
			break
		var line: String = received_text.substr(0, newline)
		received_text = received_text.substr(newline + 1)
		consume_line(line)
		if failed:
			return

	if received_text.length() > MAX_MESSAGE_BYTES:
		fail_connection("Python message too large")


func _process(delta: float) -> void:
	if failed:
		queue_redraw()
		return

	peer.poll()
	var connection_status: int = peer.get_status()
	if not connected_once:
		connect_elapsed += delta
		retry_elapsed += delta
		if connection_status == StreamPeerTCP.STATUS_CONNECTED:
			connected_once = true
			status_text = "Connected to Python"
		elif connect_elapsed > CONNECTION_TIMEOUT_SECONDS:
			fail_connection("Could not reach Python. Check the Python process and port 5050.")
		elif retry_elapsed >= CONNECTION_RETRY_SECONDS and connection_status != StreamPeerTCP.STATUS_CONNECTING:
			retry_elapsed = 0.0
			attempt_connect()
		queue_redraw()
		return

	if not finished:
		if connection_status == StreamPeerTCP.STATUS_CONNECTED:
			read_stream()
		else:
			fail_connection("Python server disconnected unexpectedly")

	if not samples.is_empty() and not failed:
		var now_usec: int = Time.get_ticks_usec()
		var elapsed: float = 0.0
		if last_tick_usec != 0:
			elapsed = (now_usec - last_tick_usec) / 1000000.0
		last_tick_usec = now_usec
		update_playback(elapsed)
	queue_redraw()


func add_trail_point(triton: Vector2, companion: Vector2, moons: Array) -> void:
	for i in range(4):
		primordial_trails[i].append(moons[i])
		if primordial_trails[i].size() > max_trail_points:
			primordial_trails[i].remove_at(0)
	triton_trail.append(triton)
	companion_trail.append(companion)
	if triton_trail.size() > max_trail_points:
		triton_trail.remove_at(0)
	if companion_trail.size() > max_trail_points:
		companion_trail.remove_at(0)


func update_playback(delta: float) -> void:
	if samples.is_empty():
		status_text = "No trajectory samples"
		return

	var end_time: float = float(samples[-1][0])
	if playing:
		playback_time = minf(playback_time + delta * playback_speed, end_time)

	# Skip directly to the two timestamps bracketing the playback clock.
	var previous_index: int = sample_index
	var low: int = sample_index
	var high: int = samples.size() - 1
	while low < high:
		var middle: int = low + ((high - low + 1) >> 1)
		if float(samples[middle][0]) <= playback_time:
			low = middle
		else:
			high = middle - 1
	sample_index = low
	var trail_start: int = maxi(previous_index, sample_index - max_trail_points)
	for i in range(trail_start, sample_index):
		add_trail_point(samples[i][1], samples[i][2], samples[i][7])

	var a: Array = samples[sample_index]
	var b: Array = samples[mini(sample_index + 1, samples.size() - 1)]
	var dt: float = float(b[0]) - float(a[0])
	var fraction: float = (playback_time - float(a[0])) / dt if dt > 0 else 0.0
	triton_position = (a[1] as Vector2).lerp(b[1] as Vector2, fraction)
	companion_position = (a[2] as Vector2).lerp(b[2] as Vector2, fraction)
	for i in range(4):
		primordial_positions[i] = (a[7][i] as Vector2).lerp(b[7][i] as Vector2, fraction)
	current_separation = triton_position.distance_to(companion_position)
	binary_energy = a[4]
	triton_energy = a[5]
	companion_energy = a[6]

	var mode: String = "Playing"
	if finished and playback_time >= end_time:
		mode = "Finished: " + finish_reason
	elif not playing:
		mode = "Paused"
	elif playback_time >= end_time:
		mode = "Waiting for Python"
	elif not finished:
		mode = "Live integration"
	status_text = "%s | t = %.1f | speed = %.0f units/s | zoom = %.2f" % [mode, playback_time, playback_speed, pixels_per_unit]


func _unhandled_key_input(event: InputEvent) -> void:
	# These only affect the local VIEW, not any Python physics parameters.
	if event is InputEventKey and event.pressed and not event.echo:
		if event.keycode == KEY_SPACE:
			playing = not playing
		elif event.keycode == KEY_UP:
			playback_speed = minf(playback_speed * 2.0, 50000.0)
		elif event.keycode == KEY_DOWN:
			playback_speed = maxf(playback_speed / 2.0, 1.0)
		elif event.keycode == KEY_EQUAL or event.keycode == KEY_KP_ADD:
			pixels_per_unit = minf(pixels_per_unit * 1.25, 50.0)
		elif event.keycode == KEY_MINUS or event.keycode == KEY_KP_SUBTRACT:
			pixels_per_unit = maxf(pixels_per_unit / 1.25, 0.01)
		elif event.keycode == KEY_C:
			if camera_mode == "neptune":
				camera_mode = "binary_cm"
			elif camera_mode == "binary_cm":
				camera_mode = "triton"
			else:
				camera_mode = "neptune"


func camera_target() -> Vector2:
	if camera_mode == "binary_cm":
		return (triton_position + companion_position) / 2.0
	if camera_mode == "triton":
		return triton_position
	return Vector2.ZERO


func simulation_to_screen(position: Vector2) -> Vector2:
	var relative: Vector2 = position - camera_target()
	return get_viewport_rect().size / 2.0 + Vector2(relative.x, -relative.y) * pixels_per_unit


func draw_trail(points: Array[Vector2], colour: Color) -> void:
	if points.size() < 2:
		return
	var screen_points: PackedVector2Array = PackedVector2Array()
	for point in points:
		screen_points.append(simulation_to_screen(point))
	draw_polyline(screen_points, colour, 1.5, true)


func energy_text(value: Variant) -> String:
	if value == null:
		return "--"
	return "%.7f" % float(value)


func _draw() -> void:
	var view_size: Vector2 = get_viewport_rect().size
	var centre: Vector2 = simulation_to_screen(Vector2.ZERO)
	var axes: Color = Color(0.4, 0.4, 0.4, 0.5)
	draw_line(Vector2(0, centre.y), Vector2(view_size.x, centre.y), axes)
	draw_line(Vector2(centre.x, 0), Vector2(centre.x, view_size.y), axes)
	draw_trail(triton_trail, Color(1.0, 0.68, 0.25, 0.70))
	draw_trail(companion_trail, Color(0.25, 0.90, 0.65, 0.70))

	for i in range(4):
		draw_trail(primordial_trails[i], PRIMORDIAL_COLOURS[i])

	# Neptune is much larger than either moon. Use a minimum screen radius
	# so it remains visible when zoomed out (visual size is not to scale).
	draw_circle(centre, maxf(18.0, pixels_per_unit), Color(0.25, 0.50, 1.0))
	if not samples.is_empty():
		draw_circle(simulation_to_screen(triton_position), 6.0, Color(1.0, 0.68, 0.25))
		draw_circle(simulation_to_screen(companion_position), 6.0, Color(0.25, 0.90, 0.65))

	var font: Font = ThemeDB.fallback_font
	if not samples.is_empty():
		for i in range(4):
			var point: Vector2 = simulation_to_screen(primordial_positions[i])
			draw_circle(point, 4.0, PRIMORDIAL_COLOURS[i])
			draw_string(font, point + Vector2(7, -7), PRIMORDIAL_NAMES[i], HORIZONTAL_ALIGNMENT_LEFT, -1, 12)
	draw_string(font, Vector2(18, 31), status_text, HORIZONTAL_ALIGNMENT_LEFT, -1, 17)
	draw_string(font, Vector2(18, 56), "Separation = %.4f  |  Specific binary energy = %s" % [current_separation, energy_text(binary_energy)], HORIZONTAL_ALIGNMENT_LEFT, -1, 16)
	draw_string(font, Vector2(18, 78), "Neptune-relative energies: Triton %s  |  Companion %s" % [energy_text(triton_energy), energy_text(companion_energy)], HORIZONTAL_ALIGNMENT_LEFT, -1, 15)
	draw_string(font, Vector2(18, 105), "Blue: Neptune  |  Orange: Triton  |  Green: Companion", HORIZONTAL_ALIGNMENT_LEFT, -1, 14)
	draw_string(font, Vector2(18, 127), "Space: pause  |  Up/Down: speed  |  +/-: zoom  |  C: camera (%s)" % camera_mode, HORIZONTAL_ALIGNMENT_LEFT, -1, 14)


func _exit_tree() -> void:
	peer.disconnect_from_host()
