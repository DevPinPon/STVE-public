# STVE · Characters from video

Turn a full-body design and short videos into transparent animation frames and timing data. Choose **2D** for a side-view sprite pack or **3D** for a character that changes view as the camera moves in Godot. The 3D player selects synchronized video sprites by viewing angle. It needs no character mesh, skeleton or rig.

Keep the original footage look or redraw every other frame with **Codex image generation or Nano Banana**. STVE prepares the grids, aligns the returned artwork, corrects colour drift and preserves the original timing. You supply your own artwork and clips. Video and image generation happen separately from the Python commands.

## Setup

Run from this folder. These commands use PowerShell and Python 3.12. Install FFmpeg on PATH for sound extraction and comparison videos. For the optional 3D preview use Godot 4.7.

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch torchvision
python -m pip install -r requirements.txt
python -m unittest discover -s tests
~~~

The tests use moving shapes and simulated pose data. They need no model weights. For GPU acceleration choose a PyTorch build compatible with your hardware. Download ViTPose for motion analysis and optionally BiRefNet for finer edges.

~~~powershell
hf download usyd-community/vitpose-base-simple --local-dir models/vitpose-base-simple
hf download ZhengPeng7/BiRefNet_dynamic --local-dir models/BiRefNet_dynamic
~~~

You can point STVE_MODELS at another folder containing these two directories. Review the model code and terms before use. The optional foreground pass executes Python from the local BiRefNet download with trust_remote_code enabled.

## Side-view sprites

Use a full-body PNG with a flat, contrasting background, visible feet and clear space around the silhouette. Replace the image path below with your file. Each initialization requires a new project folder.

~~~powershell
python -m stve 2d projects/side path/to/design.png
~~~

Check `projects/side/staged/01-sample-start.png`. Use it as the first frame in your video tool, or match the framing in existing footage. Aim for 24 fps at 1920 × 1080. A starting prompt for the main clip follows.

> Hold a ready stance facing right. Run to the right, turn, run to the left, stop and face right. Perform one clear signature move with the arm fully extended, then return to ready. Keep the full body in frame, the camera locked and the background flat grey. Preserve the design and scale. No cuts, camera motion, particles or cast shadows.

Save the video as `projects/side/clips/main-01-sample.mp4`. Optionally add `idle-01-sample.mp4` showing a few cycles of quiet breathing in the same stance.

~~~powershell
python -m stve.sprite_stages projects/side extract
python -m stve.sprite_stages projects/side sheet --kind frames
python -m stve.sprite_stages projects/side ranges --freeze
~~~

Compare the numbered sheet in `.stve/sheets/` inside the project with `overrides.json`. Adjust the inclusive run and power frame ranges to isolate one seamless stride and the full move. Run `idle_loop` if you supplied an idle clip. Run `rematte` if you installed BiRefNet. Both use the same command prefix as `extract`.

### Redraw every other frame

Skip to **Pack** to keep the video frames. Otherwise run this after choosing ranges and cleaning edges.

~~~powershell
python -m stve.redraw_stage projects/side plan --clip 01-sample --step 2
~~~

1. Open `projects/side/redraw/01-sample/PAINT.txt`. Each 4 × 3 sheet holds poses sampled at frames 0, 2, 4 and so on. Later sheets repeat one pose to measure colour changes across sheets.
2. For each sheet, give Codex with image generation or Nano Banana the **grid first** (`sNN-in.png`), **design second** (`projects/side/heroes/01-sample.png`) and the exact generated `prompt.txt`. Make one image per sheet. Keep the 1536 × 1024 canvas, panel order, foot line and poses. Save each result beside its input as `sNN-out.png`, retaining the same number.
3. Check for missing outputs and correct colour and placement.

~~~powershell
python -m stve.redraw_stage projects/side status
python -m stve.redraw_stage projects/side fix --clip 01-sample
~~~

Review `fixed/eval/compare.mp4` and `fixed/report.json` in the redraw folder. Check hands, face, foot contact and transitions between grids. Redo any faulty sheet and run fix again. Apply once the full sequence looks right.

~~~powershell
python -m stve.redraw_stage projects/side apply --clip 01-sample
~~~

At 24 fps each drawing holds for two frames, giving 12 unique poses per second. The original crops stay in the run's `footage/` folder. To restore them use `python -m stve.redraw_stage projects/side revert --clip 01-sample` and pack again.

### Pack

~~~powershell
python -m stve.sprite_stages projects/side pack
~~~

Inspect `projects/side/_gen/pack-01-sample.jpg` and use the PNGs and `hero.json` in `projects/side/game/assets/heroes/01-sample/`. Check source audio before sharing a pack. The packer can carry sound from clips.

## Directional characters in 3D

Start with a front view. The planner prints starting images, prompts, durations and missing jobs. Generate or record each requested clip separately.

~~~powershell
python -m stve 3d projects/turn path/to/design.png
python -m stve.video3d projects/turn plan
~~~

Use `staged/turntable-start.png` for an eight-second full rotation in place. Save `projects/turn/clips/turntable.mp4`, then run the following command.

~~~powershell
python -m stve.video3d projects/turn sheet --turntable
~~~

Read the frame numbers from `projects/turn/.stve/sheets/turntable.jpg`. In `projects/turn/.stve/project.json` replace the empty `turntable_frames` object with your picks for front, front-left, left, back-left and back. Example numbers only, assuming a uniform turn toward screen left.

~~~json
{"s": 0, "sw": 24, "w": 48, "nw": 72, "n": 96}
~~~

~~~powershell
python -m stve.video3d projects/turn frames
python -m stve.video3d projects/turn plan
~~~

Use each staged direction image to make its idle and run videos **in place**. Keep the camera, facing angle, scale and stride tempo consistent. Save them under `projects/turn/clips/` using the job names, such as `idle-s.mp4` and `run-sw.mp4`. The default five filmed directions cover eight views by mirroring three. Check asymmetric details before relying on reflections.

~~~powershell
python -m stve.video3d projects/turn build --no-rematte
python -m stve.video3d projects/turn sheet --sync
python -m stve.video3d projects/turn sheet --standing
$pack = (Resolve-Path projects/turn/character).Path
godot --path stage3d -- "--character=$pack" --playtest
~~~

Compare the feet at matching stride phases and orbit the preview to check direction changes. For finer edges run the build again without `--no-rematte` after installing BiRefNet. The portable output is the whole `character/` folder including `character.json`.

## Keep source material private

Keep designs, clips, prompts, model files and generated packs under the ignored projects or models folders. Check staged changes before committing. The CLI has no image service credentials and makes no generation requests. Only supply material you intend to share with an external image or video service.
