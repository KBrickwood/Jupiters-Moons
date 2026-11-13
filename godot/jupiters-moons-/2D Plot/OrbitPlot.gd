extends Node2D

# Attach to the existing child Node2D called OrbitPlot.
# Draws Neptune at the origin and both moving binary members.

@export var pixels_per_unit: float = 2.0
@export_range(0.0, 5000.0, 1.0) var playback_speed: float = 100.0

const HOST = "127.0.0.1"
const PORT = 5050
const BATCH_SIZE = 128
const MAX_READ_BYTES = 32768
const MAX_MESSAGE_BYTES = 131072
const REFILL_SAMPLES = 160
const MAX_BUFFER_SAMPLES = 512
const MAX_TRAIL_POINTS = 4000

var peer := StreamPeerTCP.new()
var received_text: String = ""
# Each sample: [time, Vector2(Triton), Vector2(Companion)]
var samples: Array = []
var sample_index: int = 0
var request_pending: bool = false
var playing: bool = true
var playback_time: float = 0.0
var triton_position := Vector2.ZERO
var companion_position := Vector2.ZERO
var triton_trail: Array[Vector2] = []
var companion_trail: Array[Vector2] = []
var status_text: String = "Connecting to Python..."
var failed: bool = false


func _ready() -> void:
	var error: Error = peer.connect_to_host(HOST, PORT)
	if error != OK:
		fail_connection("Could not connect to Python.")


func fail_connection(message: String) -> void:
	failed = true
	status_text = message
	peer.disconnect_from_host()


func read_stream() -> void:
	var available: int = peer.get_available_bytes()
	if available > 0:
		var result: Array = peer.get_partial_data(mini(available, MAX_READ_BYTES))
		if result[0] != OK:
			fail_connection("Failed reading Python data")
			return
		var bytes: PackedByteArray = result[1]
		received_text += bytes.get_string_from_utf8()

	var newline: int = received_text.find("\n")
	if newline == -1:
		if received_text.length() > MAX_MESSAGE_BYTES:
			fail_connection("Python message too large")
		return

	var decoded: Variant = JSON.parse_string(received_text.substr(0, newline))
	received_text = received_text.substr(newline + 1)
	if not decoded is Array or decoded.size() != BATCH_SIZE:
		fail_connection("Invalid batch from Python")
		return

	for row in decoded:
		if not row is Array or row.size() != 5:
			fail_connection("Expected [time, tx, ty, cx, cy]")
			return
		var t: float = float(row[0])
		var triton := Vector2(float(row[1]), float(row[2]))
		var companion := Vector2(float(row[3]), float(row[4]))
		if not is_finite(t) or not triton.is_finite() or not companion.is_finite():
			fail_connection("Non-finite sample received")
			return
		if not samples.is_empty() and t <= float(samples[-1][0]):
			fail_connection("Sample times are not increasing")
			return
		samples.append([t, triton, companion])

	request_pending = false
	if samples.size() > MAX_BUFFER_SAMPLES:
		fail_connection("Sample buffer exceeded limit")


func _process(delta: float) -> void:
	if not failed:
		peer.poll()
		var connection_status: int = peer.get_status()
		if connection_status == StreamPeerTCP.STATUS_CONNECTED:
			read_stream()
			if not failed:
				update_playback(delta)
				# Keep the interpolation endpoint and discard older samples.
				if sample_index > 0:
					samples = samples.slice(sample_index)
					sample_index = 0
				if samples.size() < REFILL_SAMPLES and not request_pending:
					var error: Error = peer.put_data("next\n".to_utf8_buffer())
					if error == OK:
						request_pending = true
					else:
						fail_connection("Could not request Python samples")
		elif connection_status == StreamPeerTCP.STATUS_ERROR or connection_status == StreamPeerTCP.STATUS_NONE:
			fail_connection("Python unavailable or disconnected")
	queue_redraw()


func add_trail_point(triton: Vector2, companion: Vector2) -> void:
	triton_trail.append(triton)
	companion_trail.append(companion)
	if triton_trail.size() > MAX_TRAIL_POINTS:
		triton_trail.remove_at(0)
	if companion_trail.size() > MAX_TRAIL_POINTS:
		companion_trail.remove_at(0)


func update_playback(delta: float) -> void:
	if samples.size() < 2:
		status_text = "Buffering..."
		return

	var target: float = playback_time
	if playing:
		target += minf(delta, 0.1) * maxf(playback_speed, 0.0)

	var waiting: bool = target > float(samples[-1][0])
	playback_time = minf(target, float(samples[-1][0]))

	while sample_index + 1 < samples.size() - 1 and float(samples[sample_index + 1][0]) <= playback_time:
		add_trail_point(samples[sample_index][1], samples[sample_index][2])
		sample_index += 1

	var a: Array = samples[sample_index]
	var b: Array = samples[sample_index + 1]
	var fraction: float = clampf((playback_time - float(a[0])) / (float(b[0]) - float(a[0])), 0.0, 1.0)
	triton_position = (a[1] as Vector2).lerp(b[1] as Vector2, fraction)
	companion_position = (a[2] as Vector2).lerp(b[2] as Vector2, fraction)

	var mode: String = "Playing"
	if not playing:
		mode = "Paused"
	elif waiting:
		mode = "Buffering"
	status_text = "%s | t = %.1f | speed = %.0f | zoom = %.2f" % [mode, playback_time, playback_speed, pixels_per_unit]


func _unhandled_key_input(event: InputEvent) -> void:
	if event is InputEventKey and event.pressed and not event.echo:
		if event.keycode == KEY_SPACE:
			playing = not playing
		elif event.keycode == KEY_UP:
			playback_speed = minf(playback_speed * 2.0, 5000.0)
		elif event.keycode == KEY_DOWN:
			playback_speed = maxf(playback_speed / 2.0, 1.0)
		elif event.keycode == KEY_EQUAL or event.keycode == KEY_KP_ADD:
			pixels_per_unit = minf(pixels_per_unit * 1.25, 50.0)
		elif event.keycode == KEY_MINUS or event.keycode == KEY_KP_SUBTRACT:
			pixels_per_unit = maxf(pixels_per_unit / 1.25, 0.01)


func simulation_to_screen(position: Vector2) -> Vector2:
	return get_viewport_rect().size / 2.0 + Vector2(position.x, -position.y) * pixels_per_unit


func draw_trail(points: Array[Vector2], colour: Color) -> void:
	if points.size() < 2:
		return
	var screen_points := PackedVector2Array()
	for point in points:
		screen_points.append(simulation_to_screen(point))
	draw_polyline(screen_points, colour, 1.5, true)


func _draw() -> void:
	var size: Vector2 = get_viewport_rect().size
	var centre: Vector2 = simulation_to_screen(Vector2.ZERO)

	draw_line(Vector2(0, centre.y), Vector2(size.x, centre.y), Color.DIM_GRAY)
	draw_line(Vector2(centre.x, 0), Vector2(centre.x, size.y), Color.DIM_GRAY)
	draw_trail(triton_trail, Color(1.0, 0.68, 0.25, 0.65))
	draw_trail(companion_trail, Color(0.25, 0.9, 0.65, 0.65))

	draw_circle(centre, 12.0, Color(0.25, 0.5, 1.0))
	if not samples.is_empty():
		draw_circle(simulation_to_screen(triton_position), 6.0, Color(1.0, 0.68, 0.25))
		draw_circle(simulation_to_screen(companion_position), 6.0, Color(0.25, 0.9, 0.65))

	draw_string(ThemeDB.fallback_font, Vector2(24, 34), status_text, HORIZONTAL_ALIGNMENT_LEFT, -1, 20)
	draw_string(ThemeDB.fallback_font, Vector2(24, 63), "Blue: Neptune   Orange: Triton   Green: Companion", HORIZONTAL_ALIGNMENT_LEFT, -1, 18)
	draw_string(ThemeDB.fallback_font, Vector2(24, 91), "Space: pause   Up/Down: speed   +/-: zoom", HORIZONTAL_ALIGNMENT_LEFT, -1, 18)


func _exit_tree() -> void:
	peer.disconnect_from_host()
