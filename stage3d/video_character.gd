extends Node3D

const ORDER := ["s", "se", "e", "ne", "n", "nw", "w", "sw"]
const WORDS := {"s": "front", "se": "front-right", "e": "right", "ne": "back-right", "n": "back", "nw": "back-left", "w": "left",
	"sw": "front-left"}
const HOLD := deg_to_rad(5.0)       # how far past a border the camera must come before a moving view changes
const FADE := 0.08                  # seconds a change of direction dissolves while she moves
const TURN_FADE := 0.06             # seconds two neighbouring standing views dissolve
const SETTLE_FADE := 0.24           # seconds between a standing view and the filmed idle of that side
const START_FADE := 0.034           # seconds between standing and running: two frames, or two outlines show at once
const RING_FADE := 0.22             # seconds between two camera-height rings
const CLIMB_FADE := 0.45            # seconds into or out of a climb from the turntable's standing views (another shot: her coat hangs

const RING_HOLD := 4.0              # degrees the camera must pass the middle between two rings before the ring changes
const SHORTEN_MIN := 0.72           # a picture is never shown shorter than this of its own height (far outside its ring)
const SHORTEN_MAX := 1.2
const PIVOT_SPEED := 560.0          # degrees a second she pivots on the spot before a run
const VOICES := 6                   # pieces of sound that can play at once
const PIVOT_SOUND_DEG := 40.0       # a pivot this big shuffles her feet audibly

var manifest := {}
var packs := {}                     # pack path -> {"meta": hero.json, "sheets": [Texture2D]}
var rings := []                     # camera-height rings, lowest first
var ring_i := 0
var facing := 0.0                   # radians about Y; forward = (sin, 0, cos)
var action := "idle"
var phase := 0.0                    # 0..1 through the action's cycle: one clock for all directions
var view := "s"                     # the nearest of the eight sides (what a moving action shows)
var locked := ""                    # a side held by hand ("" = chosen by the camera)
var world_height := 1.7
var px := 0.007                     # metres per sprite pixel
var front: Sprite3D
var back: Sprite3D                  # what it is dissolving from
var caster: Sprite3D                # seen by the sun only: casts her shadow
var shadow: MeshInstance3D
var sun := Vector3(0.5, 0.6, 0.6)   # towards the sun (the stage sets it from its light)
var tint := Color(1, 1, 1)          # a touch of the scene's light on the painted colours
var cur := {}                       # the picture in front: {"kind": "dir", "dir", "act", "ring"} or {"kind": "turn", "idx", "mirror", "ring"}
var prev := {}
var fade := 0.0
var fade_len := FADE
var rel_deg := 0.0                  # her facing against the camera, degrees: 0 towards it, + to the right of the screen
var cam_elevation := 0.0            # how far above her the camera looks from, degrees
var last_rel := 0.0
var still := 0.0                    # seconds that angle has been at rest
var settled := false                # showing the filmed idle of one of the eight sides
var clock := 0.0
var breath := 0.0
var speed_now := 0.0                # metres a second she is moving at
var speed_top := 1.0
var climbs := {}                    # side -> {"pack", "mirror", "elev": PackedFloat32Array}: the climb shots
var climb_from := 18.0              # above this camera height a standing character comes from the climbs
var climb_top := 0.0                # the lowest of the climbs' highest frames
var climbing := false
var voices: Array[AudioStreamPlayer3D] = []
var voice_i := 0
var muted := false                  # --mute; M in the playtest
var pivoting := false
var pivot_quiet := 0.0              # seconds until a pivot may shuffle again
signal sound_played(file: String)   # a piece started (the stage check counts them)

func load_character(folder: String) -> bool:
	var path := folder.path_join("character.json")
	if not FileAccess.file_exists(path):
		push_error("no character.json in " + folder)
		return false
	manifest = JSON.parse_string(FileAccess.get_file_as_string(path))
	world_height = float(manifest.get("height_m", 1.7))
	px = world_height / float(manifest.get("target_height", 242.0))
	var listed = manifest.get("rings")
	if listed is Array and listed.size() > 0:
		rings = listed.duplicate(true)
	else:
		rings = [{"name": "eye", "elevation": 0.0, "directions": manifest["directions"], "sync": manifest.get("sync", {}),
			"cycle_seconds": manifest.get("cycle_seconds", {}), "turn": manifest.get("turn")}]
	var names := []
	for ring in rings:
		for dir_name in ring["directions"]:
			names.append(String(ring["directions"][dir_name]["pack"]))
		var list := PackedFloat32Array()
		var turn = ring.get("turn")
		if turn is Dictionary and turn.has("angles"):
			names.append(String(turn["pack"]))
			for a in turn["angles"]:
				list.append(float(a))
		ring["angles"] = list
	var cl = manifest.get("climbs")
	if cl is Dictionary and cl.has("directions"):
		climb_from = float(cl.get("from_deg", 18.0))
		climb_top = float(cl.get("top_deg", 0.0))
		for side in cl["directions"]:
			var c: Dictionary = cl["directions"][side]
			var el := PackedFloat32Array()
			for e in c["elevations"]:
				el.append(float(e))
			climbs[String(side)] = {"pack": String(c["pack"]), "mirror": bool(c.get("mirror", false)), "elev": el}
			names.append(String(c["pack"]))
	for pack_name in names:
		if packs.has(pack_name):
			continue
		var base := folder.path_join(pack_name)
		var meta = JSON.parse_string(FileAccess.get_file_as_string(base.path_join("hero.json")))
		var sheets := []
		for s in meta["sheets"]:
			if String(s["kind"]) != "body":
				continue
			var img := Image.load_from_file(base.path_join(String(s["file"])))
			if img == null:
				push_error("cannot read " + base.path_join(String(s["file"])))
				return false
			img.generate_mipmaps()
			sheets.append(ImageTexture.create_from_image(img))
		packs[pack_name] = {"meta": meta, "sheets": sheets, "sounds": _load_sounds(base, meta)}
	if not dirs().has(view):
		view = String(dirs().keys()[0])
	back = _sprite(0)
	front = _sprite(1)
	back.visible = false
	caster = _sprite(0)
	caster.billboard = BaseMaterial3D.BILLBOARD_DISABLED
	caster.alpha_cut = SpriteBase3D.ALPHA_CUT_DISCARD          # the shadow pass needs a hard outline
	caster.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_SHADOWS_ONLY

	shadow = MeshInstance3D.new()
	var quad := QuadMesh.new()
	quad.size = Vector2(world_height * 0.44, world_height * 0.44)
	quad.orientation = PlaneMesh.FACE_Y
	shadow.mesh = quad
	var grad := Gradient.new()
	grad.set_color(0, Color(0, 0, 0, 0.5))
	grad.set_color(1, Color(0, 0, 0, 0.0))
	var tex := GradientTexture2D.new()
	tex.gradient = grad
	tex.fill = GradientTexture2D.FILL_RADIAL
	tex.fill_from = Vector2(0.5, 0.5)
	tex.fill_to = Vector2(1.0, 0.5)
	var mat := StandardMaterial3D.new()
	mat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	mat.albedo_texture = tex
	mat.render_priority = -1
	shadow.material_override = mat
	shadow.position = Vector3(0, 0.012, 0)
	add_child(shadow)
	cur = {"kind": "dir", "dir": view, "act": action, "ring": 0}
	_apply(front, cur)
	for i in VOICES:
		var v := AudioStreamPlayer3D.new()
		v.unit_size = 6.0
		v.max_db = 3.0
		v.position = Vector3(0, world_height * 0.15, 0)
		add_child(v)
		voices.append(v)
	if "--mute" in OS.get_cmdline_user_args():
		muted = true
	return true

func _load_sounds(base: String, meta: Dictionary) -> Dictionary:
	var out := {}
	var files: Array = []
	for an in meta.get("animations", {}):
		for piece in meta["animations"][an].get("sounds", []):
			files.append(String(piece["file"]))
	var extras: Dictionary = meta.get("sound", {}).get("extras", {})
	for name in extras:
		for piece in extras[name]:
			files.append(String(piece["file"]))
	for f in files:
		var path := base.path_join(f)
		if not out.has(f) and FileAccess.file_exists(path):
			var st := AudioStreamOggVorbis.load_from_file(path)
			if st != null:
				out[f] = st
	return out

func _sound(pack_name: String, file: String) -> void:
	if muted or voices.is_empty() or not packs.has(pack_name):
		return
	var st: AudioStream = packs[pack_name]["sounds"].get(file)
	if st == null:
		return
	var v: AudioStreamPlayer3D = voices[voice_i]
	for k in voices.size():
		var c: AudioStreamPlayer3D = voices[(voice_i + k) % voices.size()]
		if not c.playing:
			v = c
			break
	voice_i = (voices.find(v) + 1) % voices.size()
	v.stream = st
	v.play()
	sound_played.emit(file)

func _steps(p0: float, p1: float) -> void:
	if action == "idle" or cur.get("kind", "") != "dir":
		return
	var f := _anim(view, action)
	var a: Dictionary = f["anim"]
	if bool(a.get("pingpong", false)) or not a.has("sounds"):
		return
	var m := _count(a)
	var shift := 0.0
	var sync: Dictionary = rings[ring_i].get("sync", {})
	if sync.has(action):
		shift = float(sync[action].get(view, 0.0))
	var pack_name := String(dirs()[view]["pack"])
	for piece in a["sounds"]:
		var pp := fposmod(float(piece["frame"]) / float(m) - shift, 1.0)
		var crossed := (pp > p0 and pp <= p1) if p1 >= p0 else (pp > p0 or pp <= p1)
		if crossed:
			_sound(pack_name, String(piece["file"]))

func _pivot_sound() -> void:
	var t = rings[0].get("turn")
	if not (t is Dictionary) or not packs.has(String(t["pack"])):
		return
	var pack_name := String(t["pack"])
	var list: Array = packs[pack_name]["meta"].get("sound", {}).get("extras", {}).get("turn", [])
	if list.is_empty():
		return
	_sound(pack_name, String(list[randi() % list.size()]["file"]))

func _sprite(priority: int) -> Sprite3D:
	var s := Sprite3D.new()
	s.centered = false

	s.billboard = BaseMaterial3D.BILLBOARD_ENABLED
	s.shaded = false
	s.double_sided = true
	s.transparent = true
	s.alpha_cut = SpriteBase3D.ALPHA_CUT_DISABLED
	s.texture_filter = BaseMaterial3D.TEXTURE_FILTER_LINEAR_WITH_MIPMAPS
	s.pixel_size = px
	s.region_enabled = true
	s.render_priority = priority
	add_child(s)
	return s

func dirs(ri: int = -1) -> Dictionary:
	return rings[ring_i if ri < 0 else ri]["directions"]

func angles(ri: int = -1) -> PackedFloat32Array:
	return rings[ring_i if ri < 0 else ri]["angles"]

func has_action(name: String) -> bool:
	return manifest.get("actions", []).has(name)

func has_turn(ri: int = -1) -> bool:
	return angles(ri).size() > 1

func set_action(name: String) -> void:
	if name != action and has_action(name):
		if cur.get("kind", "") == "dir":
			cur["phase"] = phase          # the picture it leaves stops where it was
		action = name
		phase = 0.0

func drive(dir: Vector3, top_speed: float, delta: float) -> void:
	dir.y = 0
	speed_top = maxf(top_speed, 0.01)
	if dir.length() < 0.01:
		pivoting = false
		speed_now = move_toward(speed_now, 0.0, top_speed * delta / 0.16)
		if speed_now <= 0.05:
			speed_now = 0.0
			set_action("idle")
		else:
			global_position += Vector3(sin(facing), 0, cos(facing)) * speed_now * delta
		return
	var want := atan2(dir.x, dir.z)
	if action != "run" and absf(wrapf(want - facing, -PI, PI)) > deg_to_rad(14.0):
		if not pivoting and absf(wrapf(want - facing, -PI, PI)) > deg_to_rad(PIVOT_SOUND_DEG) and pivot_quiet <= 0.0:
			_pivot_sound()
			pivot_quiet = 0.45
		pivoting = true
		facing = rotate_toward(facing, want, deg_to_rad(PIVOT_SPEED) * delta)
		return
	pivoting = false
	facing = rotate_toward(facing, want, deg_to_rad(320.0) * delta)
	set_action("run")
	speed_now = move_toward(speed_now, top_speed, top_speed * delta / 0.28)
	global_position += Vector3(sin(facing), 0, cos(facing)) * speed_now * delta

func rel_angle(to_viewer: Vector3) -> float:
	var fwd := Vector3(sin(facing), 0, cos(facing))
	to_viewer.y = 0
	if to_viewer.length() < 0.001:
		return deg_to_rad(rel_deg)
	to_viewer = to_viewer.normalized()
	var right := Vector3.UP.cross(to_viewer)
	return atan2(fwd.dot(right), fwd.dot(to_viewer))

func view_for(cam: Camera3D) -> String:
	var ang := rel_angle(cam.global_position - global_position)
	var centre := float(ORDER.find(view)) * PI / 4.0
	if absf(wrapf(ang - centre, -PI, PI)) <= PI / 8.0 + HOLD:
		return view
	var want: String = ORDER[posmod(int(round(ang / (PI / 4.0))), 8)]
	return want if dirs().has(want) else view

func view_from(to_viewer: Vector3, ri: int = -1) -> String:
	var want: String = ORDER[posmod(int(round(rel_angle(to_viewer) / (PI / 4.0))), 8)]
	return want if dirs(ri).has(want) else view

func takes_over(i: int) -> float:
	var r: Dictionary = rings[i]
	if r.has("takes_over_deg") and r["takes_over_deg"] != null:
		return float(r["takes_over_deg"])
	return (float(rings[i - 1]["elevation"]) + float(r["elevation"])) * 0.5 + 4.5

func ring_for(elev: float) -> int:
	if rings.size() < 2:
		return 0
	var i := ring_i
	while i + 1 < rings.size() and elev >= takes_over(i + 1) + RING_HOLD:
		i += 1
	while i > 0 and elev <= takes_over(i) - RING_HOLD:
		i -= 1
	return i

func _anim(dir_name: String, act: String, ri: int = -1) -> Dictionary:
	var d: Dictionary = dirs(ri)[dir_name]
	var pack: Dictionary = packs[String(d["pack"])]
	var anims: Dictionary = pack["meta"]["animations"]

	var a: Dictionary = anims[act] if anims.has(act) else (anims["idle"] if anims.has("idle") else anims[anims.keys()[0]])
	return {"anim": a, "sheets": pack["sheets"], "mirror": bool(d.get("mirror", false))}

func cycle_seconds(dir_name: String, act: String = "") -> float:
	if act == "":
		act = action
	var common: Dictionary = rings[ring_i].get("cycle_seconds", {})
	if common.has(act):
		return float(common[act])
	var a: Dictionary = _anim(dir_name, act)["anim"]
	return float(_count(a)) / maxf(float(a["fps"]), 1.0)

func _count(a: Dictionary) -> int:
	var n: int = a["frames"].size()
	return 2 * n - 2 if bool(a.get("pingpong", false)) and n > 2 else n

func _pic(fr: Dictionary, sheets: Array, mirror: bool) -> Dictionary:
	var r: Array = fr["rect"]
	var o: Array = fr["offset"]
	return {"tex": sheets[int(fr["sheet"])], "region": Rect2(float(r[0]), float(r[1]), float(r[2]), float(r[3])),
		"offset": Vector2(float(o[0]), float(o[1])), "mirror": mirror}

func frame_of(dir_name: String, act: String = "", p: float = -1.0, ri: int = -1) -> Dictionary:
	if act == "":
		act = action
	if p < 0.0:
		p = phase
	if ri < 0:
		ri = ring_i
	var f := _anim(dir_name, act, ri)
	var shift := 0.0
	var sync: Dictionary = rings[ri].get("sync", {})
	if sync.has(act):
		shift = float(sync[act].get(dir_name, 0.0))
	var frames: Array = f["anim"]["frames"]
	var m := _count(f["anim"])
	var i := clampi(int(fposmod(p + shift, 1.0) * m), 0, m - 1)
	if i >= frames.size():
		i = m - i                                  # on the way back
	return _pic(frames[i], f["sheets"], f["mirror"])

func turn_index(deg: float, ri: int = -1) -> int:
	var list := angles(ri)
	var best := 0
	var err := 1e9
	for i in list.size():
		var e := absf(list[i] - deg)
		if e < err:
			err = e
			best = i
	return best

func frame_turn(idx: int, mirror: bool, ri: int = -1) -> Dictionary:
	var t: Dictionary = rings[ring_i if ri < 0 else ri]["turn"]
	var pack: Dictionary = packs[String(t["pack"])]
	var frames: Array = pack["meta"]["animations"][String(t["action"])]["frames"]
	return _pic(frames[clampi(idx, 0, frames.size() - 1)], pack["sheets"], mirror)

func climb_index(side: String, elev: float) -> int:
	var el: PackedFloat32Array = climbs[side]["elev"]
	var best := 0
	var err := 1e9
	for i in el.size():
		var e := absf(el[i] - elev)
		if e < err:
			err = e
			best = i
	return best

func frame_climb(side: String, idx: int) -> Dictionary:
	var c: Dictionary = climbs[side]
	var pack: Dictionary = packs[String(c["pack"])]
	var frames: Array = pack["meta"]["animations"]["climb"]["frames"]
	return _pic(frames[clampi(idx, 0, frames.size() - 1)], pack["sheets"], bool(c["mirror"]))

func _frame(st: Dictionary) -> Dictionary:
	var ri := int(st.get("ring", 0))
	if String(st.get("kind", "dir")) == "climb":
		return frame_climb(String(st["dir"]), int(st["idx"]))
	if String(st.get("kind", "dir")) == "turn":
		return frame_turn(int(st["idx"]), bool(st["mirror"]), ri)
	return frame_of(String(st["dir"]), String(st["act"]), float(st.get("phase", -1.0)), ri)

func _apply(s: Sprite3D, st: Dictionary) -> void:
	var f := _frame(st)
	var region: Rect2 = f["region"]
	var o: Vector2 = f["offset"]
	s.texture = f["tex"]
	s.region_rect = region
	s.flip_h = f["mirror"]

	var left := o.x if not f["mirror"] else -(o.x + region.size.x)
	s.offset = Vector2(left, -(o.y + region.size.y))

func _same(a: Dictionary, b: Dictionary) -> bool:
	if a.get("kind", "") == "climb" and b.get("kind", "") == "climb":
		return a["dir"] == b["dir"] and a["idx"] == b["idx"]          # a climb picture does not belong to a ring
	if a.get("kind", "") != b.get("kind", "") or int(a.get("ring", 0)) != int(b.get("ring", 0)):
		return false
	if a["kind"] == "turn":
		return a["idx"] == b["idx"] and a["mirror"] == b["mirror"]
	return a["dir"] == b["dir"] and a["act"] == b["act"]

func _standing(rel: float, ri: int) -> Dictionary:
	if not has_turn(ri):
		return {}
	var t: Dictionary = rings[ri]["turn"]
	if rel > 0.0 and not bool(t.get("mirror", true)):
		return {}
	return {"kind": "turn", "idx": turn_index(absf(rel), ri), "mirror": rel > 0.0, "ring": ri}

func tick(delta: float, cam: Camera3D) -> void:
	if front == null:
		return
	clock += delta

	var tempo := clampf(speed_now / speed_top, 0.72, 1.0) if action == "run" and speed_now > 0.0 else 1.0
	var was := phase
	phase = fposmod(phase + delta * tempo / maxf(cycle_seconds(view), 0.05), 1.0)
	pivot_quiet = maxf(0.0, pivot_quiet - delta)
	_steps(was, phase)
	var to_cam := cam.global_position - global_position
	var rel := rad_to_deg(rel_angle(to_cam))
	var speed := absf(wrapf(rel - last_rel, -180.0, 180.0)) / maxf(delta, 0.0001)     # degrees a second
	still = still + delta if speed < 12.0 else 0.0
	last_rel = rel
	rel_deg = rel

	cam_elevation = rad_to_deg(atan2(to_cam.y - world_height * 0.5, maxf(Vector2(to_cam.x, to_cam.z).length(), 0.001)))
	ring_i = ring_for(cam_elevation)
	view = locked if locked != "" and dirs().has(locked) else view_for(cam)
	var st := {"kind": "dir", "dir": view, "act": action, "ring": ring_i}

	if not climbs.is_empty() and action == "idle" and locked == "":
		climbing = (cam_elevation > climb_from - 2.0) if climbing else (cam_elevation > climb_from + 2.0)
	else:
		climbing = false
	if climbing and climbs.has(view):
		settled = false
		st = {"kind": "climb", "dir": view, "idx": climb_index(view, cam_elevation), "ring": ring_i}
	elif action == "idle" and has_turn() and locked == "":
		var nearest := roundf(rel / 45.0) * 45.0
		var off := absf(rel - nearest)

		settled = (off < 9.0 and speed < 40.0) if settled else (off < 4.0 and still > 0.45)
		var side: String = ORDER[posmod(int(round(nearest / 45.0)), 8)]
		if settled and dirs().has(side):
			st = {"kind": "dir", "dir": side, "act": "idle", "ring": ring_i}
		else:
			var stand := _standing(rel, ring_i)
			if not stand.is_empty():
				st = stand
	else:
		settled = false
	if not _same(st, cur):
		var secs := FADE
		if st["kind"] == "climb" and cur.get("kind", "") == "climb":

			secs = 0.0 if st["dir"] == cur["dir"] else TURN_FADE * 2.0
		elif (st["kind"] == "climb") != (cur.get("kind", "") == "climb"):
			if not (action == "idle" and String(cur.get("act", "idle")) == "idle"):
				secs = START_FADE
			elif st["kind"] == "turn" or cur.get("kind", "") == "turn":
				secs = CLIMB_FADE
			else:
				secs = SETTLE_FADE
		elif int(st["ring"]) != int(cur.get("ring", 0)):
			secs = RING_FADE
		elif st["kind"] == "turn" and cur.get("kind", "") == "turn":
			secs = 0.0 if speed > 110.0 else TURN_FADE       # a fast turn plays like film: no dissolve
		elif st["kind"] != cur.get("kind", ""):

			if action == "idle" and String(cur.get("act", "idle")) == "idle":
				secs = 0.0 if speed > 110.0 else SETTLE_FADE
			else:
				secs = START_FADE
		elif st.get("act", "") != cur.get("act", ""):
			secs = START_FADE
		prev = cur
		cur = st
		fade = secs
		fade_len = maxf(secs, 0.001)
	_apply(front, cur)

	breath = move_toward(breath, 1.0 if (cur["kind"] == "turn" or cur["kind"] == "climb") else 0.0, delta * 3.0)
	var stretch := 1.0 + 0.0045 * breath * sin(clock * TAU / 3.8)
	front.scale = Vector3(1.0, stretch * _shorten(cur), 1.0)
	back.scale = Vector3(1.0, stretch * _shorten(prev), 1.0) if not prev.is_empty() else front.scale

	caster.rotation.y = atan2(sun.x, sun.z)
	var sun_st := {"kind": "dir", "dir": view_from(sun, 0), "act": action, "ring": 0}
	if cur["kind"] == "turn":
		var s2 := _standing(rad_to_deg(rel_angle(sun)), 0)
		if not s2.is_empty():
			sun_st = s2
	_apply(caster, sun_st)
	caster.scale = Vector3(1.0, stretch, 1.0)
	if fade > 0.0 and not prev.is_empty():
		fade = maxf(0.0, fade - delta)
		var t := 1.0 - fade / fade_len
		_apply(back, prev)
		back.visible = true
		front.modulate = Color(tint.r, tint.g, tint.b, smoothstep(0.0, 0.7, t))
		back.modulate = Color(tint.r, tint.g, tint.b, 1.0 - smoothstep(0.45, 1.0, t))
	else:
		back.visible = false
		front.modulate = Color(tint.r, tint.g, tint.b, 1.0)

func _shorten(st: Dictionary) -> float:
	if String(st.get("kind", "")) == "climb":
		var el: PackedFloat32Array = climbs[String(st["dir"])]["elev"]
		var e := deg_to_rad(clampf(cam_elevation, 0.0, 85.0))
		var r := deg_to_rad(clampf(el[clampi(int(st["idx"]), 0, el.size() - 1)], 0.0, 80.0))
		return clampf(cos(e) / cos(r), SHORTEN_MIN, SHORTEN_MAX)
	return foreshorten(int(st.get("ring", 0)))

func foreshorten(ri: int) -> float:
	var e := deg_to_rad(clampf(cam_elevation, 0.0, 85.0))
	var r := deg_to_rad(clampf(float(rings[ri]["elevation"]), 0.0, 80.0))
	return clampf(cos(e) / cos(r), SHORTEN_MIN, SHORTEN_MAX)

func covered_up_to() -> float:

	if not climbs.is_empty():
		return climb_top + 2.0
	var top := 0.0
	for r in rings:
		top = maxf(top, float(r["elevation"]) + 18.0)
	return top

func view_label() -> String:
	var ring := ""
	if rings.size() > 1:
		ring = "  ·  ring \"%s\" (filmed from %d degrees up)" % [String(rings[ring_i]["name"]), int(round(float(rings[ring_i]["elevation"])))]
	if cur.get("kind", "") == "climb":
		var el: PackedFloat32Array = climbs[String(cur["dir"])]["elev"]
		return "climb shot, %s side, filmed from %d degrees%s" % [String(WORDS[String(cur["dir"])]), int(round(el[int(cur["idx"])])),
			"  (mirrored)" if bool(climbs[String(cur["dir"])]["mirror"]) else ""]
	if cur.get("kind", "") == "turn":
		return "standing view %d of %d, %d degrees %s" % [int(cur["idx"]) + 1, angles().size(), int(round(absf(rel_deg))),
			"(mirrored)" if bool(cur["mirror"]) else ""] + ring
	var d: Dictionary = dirs()[view]
	return String(WORDS[view]) + ("  (mirror of " + String(WORDS[String(d["pack"]).get_file()]) + ")" if bool(d.get("mirror", false)) else "") + ring
