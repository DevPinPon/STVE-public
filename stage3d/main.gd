extends Node3D

const VideoCharacter = preload("res://video_character.gd")

const BACKDROPS := [
	{"sky": Color(0.08, 0.1, 0.25), "horizon": Color(0.6, 0.43, 0.5), "ground": Color(0.33, 0.35, 0.44), "seam": Color(0.11, 0.11, 0.16),
		"sun": Color(1.0, 0.87, 0.74), "ambient": Color(0.36, 0.41, 0.64)},
	{"sky": Color(0.7, 0.78, 0.92), "horizon": Color(0.94, 0.95, 0.97), "ground": Color(0.8, 0.8, 0.82), "seam": Color(0.55, 0.55, 0.6),
		"sun": Color(1.0, 0.98, 0.94), "ambient": Color(0.7, 0.72, 0.78)},
	{"sky": Color(0.8, 0.0, 0.8), "horizon": Color(1.0, 0.0, 1.0), "ground": Color(0.7, 0.0, 0.7), "seam": Color(0.45, 0.0, 0.45),
		"sun": Color(1.0, 1.0, 1.0), "ambient": Color(0.8, 0.8, 0.8)},
]
const CIRCLE_R := 2.3
const LANE_X := 1.0                  # the middle of the clear lane she runs down

class Strip:
	extends Control
	var chr                        # the VideoCharacter
	var font: Font
	const H := 158.0

	func _cell(box: Rect2, f: Dictionary, k: float, on: bool, words: String, sub: String) -> void:
		draw_rect(box, Color(0.2, 0.17, 0.34, 0.95) if on else Color(0.09, 0.08, 0.17, 0.9))
		if not f.is_empty():
			var region: Rect2 = f["region"]
			var o: Vector2 = f["offset"]
			var foot := Vector2(box.position.x + box.size.x * 0.5, box.end.y - 38)
			var left: float = o.x if not f["mirror"] else -(o.x + region.size.x)
			var dst := Rect2(foot + Vector2(left, o.y) * k, region.size * k)
			if f["mirror"]:
				dst.size.x = -dst.size.x          # a negative width draws it flipped, in the same place
			draw_texture_rect_region(f["tex"], dst, region, Color(1, 1, 1, 1.0 if on else 0.5))
		draw_string(font, Vector2(box.position.x, box.end.y - 20), words, HORIZONTAL_ALIGNMENT_CENTER, box.size.x, 13,
			Color(1, 0.95, 0.8) if on else Color(0.74, 0.72, 0.84))
		draw_string(font, Vector2(box.position.x, box.end.y - 6), sub, HORIZONTAL_ALIGNMENT_CENTER, box.size.x, 10, Color(0.62, 0.6, 0.74))
		if on:
			draw_rect(box, Color(1.0, 0.82, 0.4, 0.7), false, 1.5)

	func _draw() -> void:
		if chr == null or chr.front == null:
			return
		var tall := float(chr.manifest.get("target_height", 284.0)) * 1.16
		var standing: bool = chr.cur.get("kind", "") == "turn"
		var n := 17 if standing else 8
		var cw := 70.0 if standing else 118.0
		var total := cw * n
		var x0 := (size.x - total) * 0.5
		var k := (H - 50.0) / tall
		draw_rect(Rect2(x0 - 10, 0, total + 20, H + 30), Color(0.03, 0.03, 0.08, 0.8))
		if standing:

			var now := int(round(chr.rel_deg / 22.5))
			for i in n:
				var deg := -180.0 + 22.5 * float(i)
				var on: bool = (i - 8) == now or (absi(now) == 8 and (i == 0 or i == 16))
				var f: Dictionary = chr.frame_turn(chr.turn_index(absf(chr.rel_deg if on else deg)), (chr.rel_deg if on else deg) > 0.0)
				_cell(Rect2(x0 + cw * i + 2, 4, cw - 4, H - 8), f, k, on, "%d°" % int(round(absf(deg))), "mirror" if deg > 0.0 else "filmed")
			draw_string(font, Vector2(x0, H + 20), "standing: %d real frames of one turntable clip (the other half mirrored)  ·  the camera's angle picks one  ·  no mesh" %
				chr.angles().size(), HORIZONTAL_ALIGNMENT_CENTER, total, 15, Color(0.86, 0.84, 0.95))
		else:
			var order: Array = chr.ORDER
			for i in n:
				var d: String = order[i]
				var entry: Dictionary = chr.dirs().get(d, {})
				var f2: Dictionary = chr.frame_of(d) if chr.dirs().has(d) else {}

				var sub := ("mirror of " + String(chr.WORDS[String(entry["pack"]).get_file()])) if bool(entry.get("mirror", false)) else "filmed"
				_cell(Rect2(x0 + cw * i + 3, 4, cw - 6, H - 8), f2, k, d == chr.view, String(chr.WORDS[d]), sub)
			draw_string(font, Vector2(x0, H + 20), "moving: eight flat sprite packs made from video, kept in step  ·  the camera's side picks one  ·  no mesh, no skeleton",
				HORIZONTAL_ALIGNMENT_CENTER, total, 15, Color(0.86, 0.84, 0.95))

var chr: Node3D
var cam: Camera3D
var env: Environment
var sun: DirectionalLight3D
var sky_mat: ProceduralSkyMaterial
var ground_mat: ShaderMaterial
var label: Label
var strip: Strip
var title := "STVE Stage 3D"
var yaw := 0.55
var pitch := 0.2
var dist := 5.6
var target_h := 0.95
var backdrop := 0
var showcase := false
var heights := ""                    # a folder: stills from five camera heights and four sides, then quit
var heights_i := -1
var heights_t := 0.0
var playtest := false
var limit_camera := true             # playtest: the camera stops where the character's footage ends
var camera_max := 0.0                # the game's camera ceiling in degrees (--camera-max, from the project file; 0: none).

var camera_over := false             # printed once when the camera went above the ceiling (the stage check fails on it)
var hint: Label
var hint_left := 9.0
var quit_after := false
var clean := false
var stills := ""
var clock := 0.0
var run_speed := 2.2
var dragging := false
var cam_pos := Vector3.ZERO          # the camera, eased
var cam_look := Vector3.ZERO
var strip_want := 1.0
var last_chapter := ""
var last_view := ""
var last_ring := -1
var shot := 0
var shot_wait := 0.0

var chapter := 0
var chapter_t := 0.0
var anchor := Vector3.ZERO
var far_cam := Vector3.ZERO

func _ready() -> void:
	var folder := ""
	for a in OS.get_cmdline_user_args():
		if a.begins_with("--character="):
			folder = a.substr(12)
		elif a == "--showcase":
			showcase = true
		elif a == "--playtest":
			playtest = true
		elif a == "--quit-after":
			quit_after = true
		elif a == "--clean":
			clean = true
		elif a.begins_with("--title="):
			title = a.substr(8)
		elif a.begins_with("--heights="):
			heights = a.substr(10)
		elif a.begins_with("--stills="):
			stills = a.substr(9)
		elif a.begins_with("--camera-max="):
			camera_max = maxf(0.0, float(a.substr(13)))
	if folder == "" and not OS.has_feature("editor"):

		var here := OS.get_executable_path().get_base_dir()
		var conf_path := here.path_join("stage.json")
		if FileAccess.file_exists(conf_path):
			var conf = JSON.parse_string(FileAccess.get_file_as_string(conf_path))
			if conf is Dictionary:
				folder = here.path_join(String(conf.get("character", "character")))
				playtest = bool(conf.get("playtest", true))
				camera_max = maxf(0.0, float(conf.get("camera_max", 0.0)))
				title = String(conf.get("title", title))
				get_window().title = title
	_world()
	chr = VideoCharacter.new()
	add_child(chr)
	if folder == "" or not chr.load_character(folder):
		push_error("give --character=<folder with character.json>")
		get_tree().quit(2)
		return
	run_speed = float(chr.manifest.get("run_speed_mps", 2.2))
	target_h = chr.world_height * 0.56
	chr.sun = sun.global_transform.basis.z               # a directional light shines along its -Z: +Z points at the sun
	chr.tint = Color(1.0, 0.97, 0.93)
	cam = Camera3D.new()
	cam.fov = 38.0
	add_child(cam)
	cam.make_current()
	var layer := CanvasLayer.new()
	add_child(layer)
	label = Label.new()
	label.position = Vector2(26, 18)
	label.add_theme_font_size_override("font_size", 21)
	label.add_theme_color_override("font_color", Color(1, 0.95, 0.82))
	label.add_theme_color_override("font_outline_color", Color(0, 0, 0))
	label.add_theme_constant_override("outline_size", 7)
	label.visible = not clean
	layer.add_child(label)
	strip = Strip.new()
	strip.chr = chr
	strip.font = ThemeDB.fallback_font
	strip.set_anchors_and_offsets_preset(Control.PRESET_BOTTOM_WIDE)
	strip.offset_top = -204
	strip.offset_bottom = -12
	strip.mouse_filter = Control.MOUSE_FILTER_IGNORE
	strip.visible = not clean
	layer.add_child(strip)
	if stills != "":
		DirAccess.make_dir_recursive_absolute(stills)
	if heights != "":
		DirAccess.make_dir_recursive_absolute(heights)
		strip_want = 0.0
		strip.modulate.a = 0.0
		label.visible = false
	if playtest:
		strip_want = 0.0
		strip.modulate.a = 0.0
		hint = Label.new()
		hint.text = "WASD or arrows: run    Q / E or right-drag: orbit    right-drag up / down or PageUp / PageDown: camera height    wheel: zoom    Z / X: turn her\nT: what she is made of    " + \
			("camera locked at %d degrees up" % int(round(camera_max)) if camera_max > 0.0 else "L: camera height limit") + \
			"    G: backdrop    M: sound    R: reset    H: these keys    Esc: close"
		hint.add_theme_font_size_override("font_size", 17)
		hint.add_theme_color_override("font_color", Color(0.92, 0.9, 0.98))
		hint.add_theme_color_override("font_outline_color", Color(0, 0, 0))
		hint.add_theme_constant_override("outline_size", 6)
		hint.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
		hint.set_anchors_and_offsets_preset(Control.PRESET_BOTTOM_WIDE)
		hint.offset_top = -66
		hint.offset_bottom = -14
		layer.add_child(hint)
	if showcase:

		chr.facing = PI
		chr.global_position = Vector3(LANE_X, 0, 0)
		strip_want = 0.0
		strip.modulate.a = 0.0
		cam_pos = chr.global_position + Vector3(0, target_h + 1.15, 5.6)
		cam_look = chr.global_position + Vector3(0, target_h, 0)
		cam.global_position = cam_pos
		cam.look_at(cam_look, Vector3.UP)
	else:
		_place_camera()
	var ring_names := []
	for r in chr.rings:
		ring_names.append("%s@%d" % [String(r["name"]), int(round(float(r["elevation"])))])
	print("STAGE READY ", chr.manifest.get("name", "?"), " rings ", ring_names, " directions ", chr.dirs().keys(), " run ", run_speed, " m/s")
	chr.sound_played.connect(_on_sound)

var heard_steps := 0
var heard_turns := 0

func _on_sound(file: String) -> void:
	if file.get_file().begins_with("x-turn-"):
		heard_turns += 1
	else:
		heard_steps += 1

func _exit_tree() -> void:
	if chr != null:
		print("SOUND ", heard_steps, " footfalls ", heard_turns, " pivots", "  (muted)" if chr.muted else "")

func _world() -> void:
	var we := WorldEnvironment.new()
	env = Environment.new()
	sky_mat = ProceduralSkyMaterial.new()
	var sky := Sky.new()
	sky.sky_material = sky_mat
	env.background_mode = Environment.BG_SKY
	env.sky = sky
	env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.ambient_light_energy = 1.0
	env.tonemap_mode = Environment.TONE_MAPPER_LINEAR       # the painted colours pass through unchanged
	env.fog_enabled = true
	env.fog_density = 0.011
	env.fog_sky_affect = 0.0
	we.environment = env
	add_child(we)

	sun = DirectionalLight3D.new()
	sun.rotation_degrees = Vector3(-36, -52, 0)
	sun.light_energy = 1.05
	sun.shadow_enabled = true
	sun.shadow_blur = 1.6
	sun.directional_shadow_mode = DirectionalLight3D.SHADOW_PARALLEL_4_SPLITS
	sun.directional_shadow_max_distance = 42.0
	add_child(sun)

	var ground := MeshInstance3D.new()
	var plane := PlaneMesh.new()
	plane.size = Vector2(240, 240)
	ground.mesh = plane
	var sh := Shader.new()
	sh.code = "shader_type spatial;\nuniform vec3 base : source_color = vec3(0.36, 0.33, 0.36);\nuniform vec3 seam : source_color = vec3(0.13, 0.11, 0.14);\nvarying vec3 wp;\nvoid vertex() { wp = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz; }\nvoid fragment() {\n\tvec2 p = wp.xz;\n\tfloat row = floor(p.y);\n\tp.x += mod(row, 2.0);\n\tvec2 c = vec2(fract(p.x * 0.5) * 2.0, fract(p.y));\n\tvec2 d = min(c, vec2(2.0, 1.0) - c);\n\tfloat w = max(fwidth(wp.x), fwidth(wp.z));\n\tfloat line = (1.0 - smoothstep(0.012, 0.012 + w * 1.5, min(d.x, d.y))) * clamp(0.03 / max(w, 0.0001), 0.0, 1.0);\n\tvec2 slab = vec2(floor(p.x * 0.5), row);\n\tfloat n = fract(sin(dot(slab, vec2(12.9898, 78.233))) * 43758.5453);\n\tfloat patch = fract(sin(dot(floor(slab / vec2(3.0, 4.0)), vec2(41.3, 17.9))) * 9631.7);\n\tALBEDO = mix(base * (0.86 + 0.22 * n) * (0.9 + 0.2 * patch), seam, line * 0.42);\n\tROUGHNESS = 0.93;\n\tSPECULAR = 0.15;\n}\n"
	ground_mat = ShaderMaterial.new()
	ground_mat.shader = sh
	ground.material_override = ground_mat
	add_child(ground)

	for side in [-1.0, 1.0]:
		var before := false
		for i in range(13):
			var hsh := absi((int(side) * 92821 + i * 68917) ^ 0x2f6b)
			var z := 14.0 - float(i) * 4.6
			var x: float = LANE_X + float(side) * 9.6
			var broken := hsh % 4 == 0
			var h := (1.1 + 0.5 * float((hsh / 5) % 4)) if broken else 4.4
			_column(Vector3(x, 0, z), h, 0.46, broken, float(hsh % 5) / 4.0)
			if before and not broken and hsh % 3 != 0:

				var beam := MeshInstance3D.new()
				var bm := BoxMesh.new()
				bm.size = Vector3(1.25, 0.55, 4.6 + 1.3)
				beam.mesh = bm
				beam.material_override = _stone(0.35)
				beam.position = Vector3(x, 0.35 + 4.4 + 0.4 + 0.275, z + 2.3)
				add_child(beam)
			before = not broken
			if hsh % 2 == 0:

				var wall := MeshInstance3D.new()
				var wm := BoxMesh.new()
				wm.size = Vector3(0.5, 0.7 + 0.25 * float(hsh % 3), 3.4)
				wall.mesh = wm
				wall.material_override = _stone(0.7)
				wall.position = Vector3(x + float(side) * 1.5, wm.size.y * 0.5, z - 2.3)
				add_child(wall)

	for i in range(22):
		var hsh2 := absi((i * 2654435761) ^ 0x51ed)
		var ridge := MeshInstance3D.new()
		var rm := BoxMesh.new()
		rm.size = Vector3(26.0 + float(hsh2 % 30), 9.0 + float((hsh2 / 31) % 22), 18.0)
		ridge.mesh = rm
		ridge.material_override = _stone(1.0)
		var ang := TAU * float(i) / 22.0 + float(hsh2 % 7) * 0.03
		var far := 105.0 + float((hsh2 / 7) % 5) * 9.0
		ridge.position = Vector3(sin(ang) * far, rm.size.y * 0.5 - 1.0, cos(ang) * far)
		ridge.rotation.y = ang + float(hsh2 % 5) * 0.2
		ridge.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		add_child(ridge)
	_backdrop()

func _stone(tone: float) -> StandardMaterial3D:
	var m := StandardMaterial3D.new()
	m.albedo_color = Color(0.5, 0.5, 0.58).lerp(Color(0.36, 0.38, 0.5), tone)
	m.roughness = 0.92
	return m

func _column(pos: Vector3, h: float, r: float, broken: bool, tone: float) -> void:
	var stone := _stone(tone)
	var base := MeshInstance3D.new()
	var bm := BoxMesh.new()
	bm.size = Vector3(r * 3.0, 0.35, r * 3.0)
	base.mesh = bm
	base.material_override = stone
	base.position = pos + Vector3(0, 0.175, 0)
	add_child(base)
	var shaft := MeshInstance3D.new()
	var cm := CylinderMesh.new()
	cm.top_radius = r * 0.86
	cm.bottom_radius = r
	cm.height = h
	cm.radial_segments = 20
	shaft.mesh = cm
	shaft.material_override = stone
	shaft.position = pos + Vector3(0, 0.35 + h * 0.5, 0)
	add_child(shaft)
	if not broken:
		var cap := MeshInstance3D.new()
		var cb := BoxMesh.new()
		cb.size = Vector3(r * 2.9, 0.4, r * 2.9)
		cap.mesh = cb
		cap.material_override = stone
		cap.position = pos + Vector3(0, 0.35 + h + 0.2, 0)
		add_child(cap)

func _backdrop() -> void:
	var b: Dictionary = BACKDROPS[backdrop]
	sky_mat.sky_top_color = b["sky"]
	sky_mat.sky_horizon_color = b["horizon"]
	sky_mat.ground_bottom_color = b["ground"].darkened(0.5)
	sky_mat.ground_horizon_color = b["horizon"]
	ground_mat.set_shader_parameter("base", b["ground"])
	ground_mat.set_shader_parameter("seam", b["seam"])
	sun.light_color = b["sun"]
	env.ambient_light_color = b["ambient"]
	env.fog_light_color = Color(b["horizon"]).lerp(b["sky"], 0.45)

func _orbit(centre: Vector3, y: float, p: float, d: float) -> Vector3:
	if camera_max > 0.0:
		p = minf(p, _lock_pitch(d))
	return centre + Vector3(0, target_h, 0) + Vector3(sin(y) * cos(p), sin(p), cos(y) * cos(p)) * d

func _lock_pitch(d: float) -> float:
	var e := deg_to_rad(camera_max)
	var half: float = chr.world_height * 0.5 if chr != null else 0.85
	var lift: float = target_h - half
	return maxf(0.0, e - asin(clampf(lift * cos(e) / maxf(d, 0.1), -1.0, 1.0)))

func _max_pitch() -> float:
	var top := 1.3
	if playtest and limit_camera and chr != null and chr.front != null:
		top = deg_to_rad(chr.covered_up_to())
	if camera_max > 0.0:
		top = minf(top, _lock_pitch(dist))
	return top

func _place_camera() -> void:
	cam_pos = _orbit(chr.global_position, yaw, pitch, dist)
	cam_look = chr.global_position + Vector3(0, target_h - 0.3, 0)
	cam.global_position = _under_ceiling(cam_pos)
	cam.look_at(cam_look, Vector3.UP)

func _under_ceiling(p: Vector3) -> Vector3:
	if camera_max <= 0.0 or chr == null:
		return p
	var mid: Vector3 = chr.global_position + Vector3(0, chr.world_height * 0.5, 0)
	var flat := Vector2(p.x - mid.x, p.z - mid.z).length()
	p.y = minf(p.y, mid.y + tan(deg_to_rad(camera_max)) * flat)
	return p

func _unhandled_input(ev: InputEvent) -> void:
	if ev is InputEventMouseButton:
		if ev.button_index == MOUSE_BUTTON_RIGHT:
			dragging = ev.pressed
		elif ev.button_index == MOUSE_BUTTON_WHEEL_UP and ev.pressed:
			dist = maxf(2.2, dist - 0.4)
		elif ev.button_index == MOUSE_BUTTON_WHEEL_DOWN and ev.pressed:
			dist = minf(14.0, dist + 0.4)
	elif ev is InputEventMouseMotion and dragging:
		yaw -= ev.relative.x * 0.008
		pitch = clampf(pitch + ev.relative.y * 0.005, 0.02, _max_pitch())
	elif ev is InputEventKey and ev.pressed and not ev.echo:
		match ev.keycode:
			KEY_ESCAPE:
				get_tree().quit()
			KEY_G:
				backdrop = (backdrop + 1) % BACKDROPS.size()
				_backdrop()
			KEY_T:
				strip_want = 0.0 if strip_want > 0.5 else 1.0
			KEY_H:
				hint_left = 0.0 if hint_left > 0.0 else 9.0
			KEY_M:
				chr.muted = not chr.muted            # her sound: the footfalls and pivots filmed with her clips
			KEY_L:
				if camera_max <= 0.0:                # the project's lock is not a limit to lift
					limit_camera = not limit_camera
				pitch = minf(pitch, _max_pitch())
			KEY_R:
				chr.global_position = Vector3.ZERO
				chr.facing = 0.0
				yaw = 0.55
				dist = 5.6
			KEY_0:
				chr.locked = ""
			_:
				if ev.keycode >= KEY_1 and ev.keycode <= KEY_8:
					chr.locked = VideoCharacter.ORDER[ev.keycode - KEY_1]

func _key(a: int, b: int = 0) -> bool:
	return Input.is_key_pressed(a) or (b != 0 and Input.is_key_pressed(b))

func _play(delta: float) -> void:
	if _key(KEY_Q):
		yaw += 1.6 * delta
	if _key(KEY_E):
		yaw -= 1.6 * delta
	if _key(KEY_PAGEUP):
		pitch = minf(pitch + 0.9 * delta, _max_pitch())
	if _key(KEY_PAGEDOWN):
		pitch = maxf(pitch - 0.9 * delta, 0.02)
	pitch = minf(pitch, _max_pitch())          # zooming in lowers the ceiling's orbit angle a little
	if _key(KEY_Z):
		chr.facing += 2.4 * delta
	if _key(KEY_X):
		chr.facing -= 2.4 * delta
	var x := float(_key(KEY_D, KEY_RIGHT)) - float(_key(KEY_A, KEY_LEFT))
	var z := float(_key(KEY_S, KEY_DOWN)) - float(_key(KEY_W, KEY_UP))

	var right := cam.global_transform.basis.x
	right.y = 0
	var fwd := cam.global_transform.basis.z
	fwd.y = 0
	chr.drive(right.normalized() * x + fwd.normalized() * z, run_speed, delta)

func _ease_cam(pos: Vector3, look: Vector3, delta: float, rate: float = 5.0) -> void:
	var k := 1.0 - exp(-rate * delta)
	cam_pos = cam_pos.lerp(pos, k)
	cam_look = cam_look.lerp(look, k)
	cam.global_position = _under_ceiling(cam_pos)
	cam.look_at(cam_look, Vector3.UP)

func _above_from() -> float:
	var lo := 90.0
	if not chr.climbs.is_empty():
		lo = chr.climb_from
	if chr.rings.size() > 1:
		lo = minf(lo, chr.takes_over(1))
	return lo

func _next_chapter() -> void:
	chapter += 1
	chapter_t = 0.0
	anchor = chr.global_position
	print("CHAPTER ", chapter, " at ", "%.2f" % clock, " s")

func _tour(delta: float) -> String:
	chapter_t += delta
	if chapter >= 9 and chapter <= 11 and chr.rings.size() < 2 and chr.climbs.is_empty():
		chapter = 12                    # nothing was filmed from above: the tour ends here
	if chapter >= 9 and chapter <= 11 and camera_max > 0.0 and camera_max < _above_from():
		chapter = 12                    # the game's camera never gets as high as the footage from above: not part of the game
	var t := chapter_t

	var high_deg := float(chr.rings[chr.rings.size() - 1]["elevation"]) + 6.0
	if not chr.climbs.is_empty():
		high_deg = maxf(high_deg, minf(chr.climb_top - 3.0, 42.0))      # within what the climbs filmed
	if camera_max > 0.0:
		high_deg = minf(high_deg, camera_max)
	var high := deg_to_rad(high_deg)
	var eye := Vector3(0, target_h, 0)
	var low := Vector3(0, target_h - 0.3, 0)          # aimed a little low: her boots stay clear of the strip
	var behind := Vector3(0, target_h + 1.15, 5.6)
	match chapter:
		0:

			chr.drive(Vector3.ZERO, run_speed, delta)
			_ease_cam(chr.global_position + behind, chr.global_position + eye, delta, 4.0)
			if t > 0.9:
				_next_chapter()
			return "a third-person run: the camera follows"
		1:

			var heading := PI + 0.95 * sin(t * TAU / 4.0) * smoothstep(0.0, 0.6, t) * (1.0 - smoothstep(7.2, 8.0, t))
			chr.drive(Vector3(sin(heading), 0, cos(heading)), run_speed, delta)
			_ease_cam(chr.global_position + behind, chr.global_position + eye, delta, 4.0)
			if t > 8.0:
				_next_chapter()
			return "a third-person run: the camera follows"
		2:

			chr.drive(Vector3.ZERO, run_speed, delta)
			if t < 0.05:
				far_cam = chr.global_position + Vector3(0, target_h + 0.9, 9.0)
			_ease_cam(far_cam, chr.global_position + eye, delta, 3.0)
			if t > 0.7:
				_next_chapter()
			return ""
		3:

			chr.facing = lerp_angle(PI, TAU, smoothstep(0.0, 1.0, t / 1.5))
			_ease_cam(far_cam, chr.global_position + eye, delta, 3.0)
			if t > 1.7:
				chr.facing = 0.0
				_next_chapter()
			return "turning on the spot: the turntable's own frames"
		4:

			chr.drive(Vector3(0, 0, 1), run_speed, delta)
			_ease_cam(far_cam, chr.global_position + eye, delta, 3.0)
			if chr.global_position.z > anchor.z + 4.4:
				_next_chapter()
			return "running back to a camera that stands still"
		5:

			chr.drive(Vector3.ZERO, run_speed, delta)
			strip_want = 1.0
			yaw = lerpf(0.0, 0.55, smoothstep(0.0, 1.0, t / 1.6))
			_ease_cam(_orbit(chr.global_position, yaw, 0.2, 5.6), chr.global_position + low, delta, 3.0)
			if t > 1.8:
				_next_chapter()
			return "how she is made"
		6:

			chr.drive(Vector3.ZERO, run_speed, delta)
			strip_want = 1.0 if t < 5.2 else 0.0
			yaw = 0.55 + TAU * smoothstep(0.0, 1.0, t / 8.5)
			_ease_cam(_orbit(anchor, yaw, 0.2, 5.6), anchor + low, delta, 6.0)
			if t > 8.7:
				_next_chapter()
			return "at rest: the camera goes all the way round her"
		7:

			strip_want = 0.0
			chr.facing = TAU * smoothstep(0.0, 1.0, t / 4.2)
			_ease_cam(_orbit(anchor, 0.55, 0.2, 5.6), anchor + eye, delta, 3.0)
			if t > 4.5:
				chr.facing = 0.0
				_next_chapter()
			return "she turns on the spot: one real picture every few degrees"
		8:

			var centre := anchor + Vector3(0, 0, -CIRCLE_R)
			var out := chr.global_position - centre
			out.y = 0
			var radial := out.normalized() if out.length() > 0.01 else Vector3(0, 0, 1)
			var along := Vector3(radial.z, 0, -radial.x)                    # the way round
			chr.drive(along + radial * (CIRCLE_R - out.length()) * 0.9, run_speed, delta)
			strip_want = 1.0 if (t > 1.2 and t < 6.0) else 0.0
			_ease_cam(_orbit(centre, 0.55, 0.3, 7.9), centre + Vector3(0, 0.1, 0), delta, 3.0)
			if t > TAU * CIRCLE_R / run_speed + 1.0:
				_next_chapter()
			return "running a circle past a camera that stands still"
		9:

			chr.drive(Vector3.ZERO, run_speed, delta)
			strip_want = 0.0
			_ease_cam(_orbit(chr.global_position, 0.55, lerpf(0.2, high, smoothstep(0.0, 1.0, t / 3.4)), 6.2), chr.global_position + low, delta, 4.0)
			if t > 4.4:
				_next_chapter()
			return "the camera climbs: footage filmed from above takes over"
		10:

			chr.drive(Vector3.ZERO, run_speed, delta)
			strip_want = 1.0 if (t > 0.8 and t < 5.0) else 0.0
			yaw = 0.55 + TAU * smoothstep(0.0, 1.0, t / 8.5)
			_ease_cam(_orbit(anchor, yaw, high, 6.2), anchor + low, delta, 6.0)
			if t > 8.8:
				_next_chapter()
			return "from above: the camera goes all the way round her"
		11:

			var centre2 := anchor + Vector3(0, 0, -CIRCLE_R)
			var out2 := chr.global_position - centre2
			out2.y = 0
			var radial2 := out2.normalized() if out2.length() > 0.01 else Vector3(0, 0, 1)
			var along2 := Vector3(radial2.z, 0, -radial2.x)
			chr.drive(along2 + radial2 * (CIRCLE_R - out2.length()) * 0.9, run_speed, delta)
			strip_want = 0.0
			_ease_cam(_orbit(centre2, 0.55, high, 8.6), centre2 + Vector3(0, 0.1, 0), delta, 3.0)
			if t > TAU * CIRCLE_R / run_speed + 1.0:
				_next_chapter()
			return "from above: running a circle"
		_:
			chr.drive(Vector3.ZERO, run_speed, delta)
			strip_want = 0.0
			_ease_cam(_orbit(chr.global_position, 0.55, 0.2, 5.6), chr.global_position + eye, delta, 2.5)
			if t > 2.0 and quit_after:
				get_tree().quit()
			return "at rest"

func _snap(name: String) -> void:
	if stills == "":
		return
	shot += 1
	var img := get_viewport().get_texture().get_image()
	img.save_png(stills.path_join("%02d-%s.png" % [shot, name.replace(" ", "-").replace(":", "").replace(",", "")]))

func _process(delta: float) -> void:
	if chr == null or cam == null or chr.front == null:
		return
	clock += delta
	var caption := ""
	if heights != "":

		heights_t += delta
		var step := int(heights_t / 0.5)
		if step >= 20:
			get_tree().quit()
			return
		pitch = deg_to_rad([10.0, 25.0, 40.0, 55.0, 70.0][step / 4])
		yaw = 0.35 + TAU * float(step % 4) / 4.0
		dist = 5.2
		chr.drive(Vector3.ZERO, run_speed, delta)
		_place_camera()
		if step != heights_i and heights_t - float(step) * 0.5 > 0.34:
			heights_i = step
			get_viewport().get_texture().get_image().save_png(heights.path_join("h%02d-%02ddeg-side%d-%s.png" % [step, int(round(rad_to_deg(pitch))), step % 4,
				String(chr.rings[chr.ring_i]["name"])]))
	elif showcase:
		caption = _tour(delta)
	else:
		_play(delta)
		_place_camera()
	chr.tick(delta, cam)
	if camera_max > 0.0 and not camera_over and chr.cam_elevation > camera_max + 0.5:
		camera_over = true                 # never expected: the stage check fails on this line
		print("CAMERA OVER ", "%.1f" % chr.cam_elevation, " degrees (ceiling ", camera_max, ") at ", "%.2f" % clock, " s")
	if chr.ring_i != last_ring:
		last_ring = chr.ring_i
		print("RING ", String(chr.rings[chr.ring_i]["name"]), " at camera ", int(round(chr.cam_elevation)), " degrees, at ", "%.2f" % clock, " s")
	strip.modulate.a = move_toward(strip.modulate.a, strip_want, delta * 2.5)
	if hint != null:
		hint_left = maxf(0.0, hint_left - delta)
		hint.modulate.a = move_toward(hint.modulate.a, 1.0 if (hint_left > 0.0 and strip_want < 0.5) else 0.0, delta * 2.0)
	if label.visible:
		if playtest:

			var note := ""
			var top: float = chr.covered_up_to()
			if chr.cam_elevation > top + 0.5:
				note = "\nabove her footage (it covers cameras up to about %d degrees up): this height needs a ring of its own  ·  L: limit on" % int(round(top))
			elif camera_max > 0.0 and chr.cam_elevation >= camera_max - 0.6:
				note = "\nthe camera stops here: locked at %d degrees up" % int(round(camera_max))
			elif limit_camera and pitch >= _max_pitch() - 0.004:
				note = "\nthe camera stops here: her footage covers cameras up to about %d degrees up  ·  L: lift the limit" % int(round(top))
			label.text = "%s\ncamera %d degrees up  ·  %s%s" % [title, int(round(maxf(chr.cam_elevation, 0.0))), chr.view_label(), note]
		else:
			label.text = title + (("\n" + caption) if caption != "" else "")
	if strip.visible and strip.modulate.a > 0.01:
		strip.queue_redraw()
	if stills != "":

		shot_wait -= delta
		if caption != last_chapter and caption != "":
			last_chapter = caption
			shot_wait = 0.5
		elif chr.view != last_view:
			last_view = chr.view
			if shot_wait <= 0.0:
				shot_wait = 0.22
		elif shot_wait <= 0.0 and shot_wait > -delta:
			_snap(("run-" if chr.action == "run" else "rest-") + chr.view)
