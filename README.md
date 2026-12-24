# Youtube-channel

Three ways to make videos for the channel:

1. **Story Shorts (narrated, animated)** — `make_story.py` turns a short script plus one image per scene into a
   vertical Short with an AI voice-over, camera moves and big word-by-word captions. `animate_story.py` can first
   turn each scene image into a moving clip with a free local video model. The voice and the animation are free.
2. **Space Shorts (code-drawn animation)** — `make_short.py` draws vertical 1080×1920 astronomy animations
   (galaxy tours, star systems, planet size comparisons) with exact labels and facts. Free, no API key needed.
3. **AI video clips (Veo)** — `pipeline.py` generates realistic 4–8 s clips with Google's Veo model (paid Gemini API).

Both can upload straight to YouTube.

## Story Shorts (narrated, illustrated)

Each story is a folder (e.g. `stories/my_story/`) with a `story.json` and one image per scene. Each scene has:

- `text`: what the narrator says. Wrap words in `*stars*` to show them in yellow in the captions.
- `image`: the scene picture (portrait, ideally 9:16 or 2:3). It is cropped to 1080×1920 and slowly zoomed/panned.
- `prompt`: how to draw the image, used by `--generate-images`.
- Optional `motion`: what should move in the scene, used by `animate_story.py` (falls back to `prompt`).
- Optional `move` (`push_in`, `pull_out`, `pan_left`, `pan_right`, `rise`, `drift`) and `hold` (extra seconds).
- Optional `clip`: an animated clip for the scene (default: the image name with `.mp4`, e.g. `s01.mp4`). If it
  exists it is played instead of the still image, slowed down up to 0.6× to fill the narration, then plays
  backward and forward again if it is still too short.
- Optional `shots`: several camera shots inside one narration line, each `{"image", "motion", "at", "move",
  "start", "end", "hold"}`. Every shot after the first hard-cuts in on the spoken word given by `at`; `start` skips the first
  seconds of a clip (e.g. a glitchy opening) and `end` cuts the clip at that second (e.g. before it breaks); `"hold": true` freezes a short clip on its last frame instead of playing it backward (for one-way actions like a bite). `animate_story.py` animates each shot from its `motion`.

The scene lasts as long as its narration. Story-level options: `voice` (any
[Edge neural voice](https://speech.platform.bing.com/consumer/speech/synthesize/readaloud/voices/list?trustedclienttoken=6A5AA1D4EAFF4E9FB37E23D68491D6F4),
default `en-US-AndrewNeural`), `rate` (e.g. `+16%`), `pitch` (e.g. `+14Hz`), `music` / `music_volume` (quiet generated background pad),
`transition` (seconds), `tail` (silent seconds after the last line, default 1.5, covers the fade-out), `caption` (`size`, `y`, `color`, `emphasis_color`) and a `youtube` section for uploads.

```json
{
  "voice": "en-US-GuyNeural",
  "scenes": [
    {"text": "In *1965*, an astronaut smuggled a sandwich into space.", "image": "s01.png",
     "prompt": "comic-style astronaut grinning at a sandwich inside a space capsule"}
  ]
}
```

```bash
# Check one frame, then render -> output/my_story.mp4 (~3 min on a laptop CPU)
python make_story.py --story stories/my_story/story.json --still 4 --output output/frame.png
python make_story.py --story stories/my_story/story.json

# Create any missing scene images from their prompts with Gemini (needs a paid GEMINI_API_KEY, ~$0.03-0.07/image)
python make_story.py --story stories/my_story/story.json --generate-images

# Render and upload
python make_story.py --story stories/my_story/story.json --upload --privacy private
```

### Animated scenes (free, needs a GPU)

`animate_story.py` turns every scene image into a ~3.4 s animated clip (`sXX.jpg` → `sXX.mp4`) with the open
[Wan 2.2 TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers) image-to-video model (Apache-2.0,
~34 GB download). It needs an NVIDIA GPU with 16 GB (a T4 takes ~7 min per scene); `make_story.py` then uses the
clips automatically.

```bash
pip install -r requirements.txt -r requirements-gpu.txt
python animate_story.py --story stories/my_story/story.json            # all scenes without a clip
python animate_story.py --story stories/my_story/story.json --scenes 3,8 --seed 1   # redo two scenes
python make_story.py --story stories/my_story/story.json
```

- The voice-over uses Microsoft Edge's free online voices (`edge-tts`, no key) and is cached in `output/.tts_cache`.
- If a `characters` reference image is set, `--generate-images` passes it to Gemini so characters look the same in every scene.
- Check facts in the narration and list your `sources` in `story.json`.

## Flat explainer Shorts (code-drawn, measured style)

`make_explainer.py` draws a flat-vector science explainer entirely in code: smooth gradient backgrounds, shaded
planets and blobs with glow, original bean-shaped mascots that blink and breathe, rounded titles, pill labels,
counters and arrows. The Guy voice reads the script, short phrase captions follow it, and every shot hard-cuts on a
spoken word. Free, no GPU, and nothing can morph or glitch because nothing is AI-generated.

The look is tuned to numbers measured from 10 vertical and 4 long-form science-explainer films
(`shorts/flat/reference/`): pace 177 words/min (`rate` defaults to `+10%`), 4-10 word hook, ~6 s shots,
~6%/s push-ins with ease-in-out, dark cool gradients with warm accents, captions at 73% of the height,
master at -14 LUFS with music ~10 dB under the voice. Use your own characters, colours and scripts.

```bash
# Check one frame, then render -> output/my_topic.mp4
python make_explainer.py --spec explainers/my_topic.json --still 3
python make_explainer.py --spec explainers/my_topic.json

# Measure the render and compare it with the reference bands (pip install -r requirements-qa.txt; needs ffmpeg/ffprobe)
python tools/visual_metrics.py measure output/my_topic.mp4 --label mine --out output/my_topic_metrics.json
python tools/visual_metrics.py compare output/my_topic_metrics.json --reference shorts/flat/reference/shorts.json

# How alive it is: things moving on their own (camera move subtracted), their speed, and colour ramps / hue shifts
python tools/scene_life.py measure output/my_topic.mp4 --out output/my_topic_life.json
python tools/scene_life.py compare output/my_topic_life.json --reference shorts/flat/reference/life.json
```

The spec lists scenes; each scene has narration `text` and one or more `shots` (the first starts with the scene, the
others cut on their `at` word). A shot has a `background` (`night`, `violet`, `sunny`, `sky`, `pink`, `forest`,
`ember`, `deep`, the colours sampled from the reference Shorts `lemon`, `aqua`, `grape`, `royal`, `sunset`,
`tangerine`, `space`, `lilac`, the darks sampled from the long-form films `midnight`, `indigo`, `abyss`, `ocean`, `lava`,
or `[top, bottom]`), a `camera` (`static`, `push`, `pull`, `pan`), optional `stars`,
and `elements` drawn in order. Optional lighting and depth: `spotlight` (`true` or `[x, y]`, soft glow behind the subject),
`grain` (film-grain strength, 0.04-0.08), `rays` (sun rays from the top-left corner), `particles` (number of floating specks; `particle_color`), `weather` (`{"type": "rain" | "snow" | "petals", "count"}`) and `vignette`
(edge darkening, 0-1). Shading tints shadows indigo and adds a lit rim, so pick saturated base colours. Positions are fractions of the frame, sizes fractions of its width; colours are hex or an accent name
(`yellow`, `cyan`, `pink`, `crimson`, `orange`, `purple`, `green`, `teal`, `white`, and the long-form accents `neon`,
`rose`, `magenta`, `rust`, `gold`, `electric`, `lavender`). The long-form look is about half dark navy/indigo with
glowing accents on top; the Shorts look is brighter. Any element may set `clip: [x, y, diameter]` to draw only inside
that circle (the content of a `magnifier`).

| Element | Main fields |
|---|---|
| `title` | `lines` (big outlined title card), `outline` |
| `character` | `size`, `color`, `mood` (`happy`, `surprised`, `worried`, `neutral`, `dead`), `wave`, `look`, `hat` (colour of a brimmed hat) |
| `ball` / `blob` | `size`, `color`, `glow`, `face` (a mood) |
| `box` | `size`, `height`, `color` |
| `pill` / `tag` | `text`, `color`, `sub` (pill only) |
| `counter` | `value`, `from` (start value), `format` (e.g. `"{:,.0f} km"`) |
| `bar` | `size`, `value` (0-1), `color` |
| `arrow` | `to` (end point), `color` |
| `image` | `path` (your own PNG art, relative to the spec) |
| `tardigrade` | `size`, `color`, `mood` (`happy`, `surprised`, `worried`, `sad`, `angry`, `dead`, `sleep`), `curl` (`[from, to]`, 0 = walking, 1 = dried ball), `curl_at`, `curl_duration`, `rim` (coloured back-light edge), `legs` (limb colour; default a cooler neighbouring hue with warm tips), `stride` (steps per second) |
| `crowd` | `count` copies of the element in `of` (default a `tardigrade`) scattered over `area` `[x0, y0, x1, y1]`, each with its own size (`size`, `spread`) and walking at about `drift` `[vx, vy]`, wrapping round; puts several movers on screen at once |
| `sun` / `cloud` / `earth` | `size`, `color`, `mood` (optional face); `earth` also `glow` |
| `landscape` | layered hills with the horizon at `pos`; `size` (use > 1 under a moving camera), `color`, `haze` (far-hill tint) |
| `leaf` | big foreground leaf (base at `pos`, pointing up); use `rotate` and place it partly off-frame to frame a shot |
| `cracked_ground` | sun-baked cracked earth with its top edge at `pos`; `size`, `color` |
| `magnifier` | zoom-in callout circle of diameter `size` with a light cone to `target`; put the zoomed content in later elements with `clip` |
| `lens` | microscope view: darkens everything outside a circle of diameter `size` (use `fixed: true`, list it after the content) |
| `zap` | zig-zag energy bolt toward `to` (radiation, electricity); `width`, `color` |
| `sparkles` | burst of twinkling stars inside `size`; `count` |
| `heat` | rising heat shimmer of height `size` |
| `cells` | dim field of drifting cells filling a square of width `size`; `count`, `color` |
| `focus` | darkens everything outside a soft circle of diameter `size` on its cue word (pull the eye to one subject; use `fixed: true`); `fade`, `color` |
| `glow` | soft payoff light to bloom behind the hero on its key word; `size`, `color`, `strength`, `spread` |
| `moss` / `drop` / `snowflake` / `satellite` / `lander` / `ruler` | `size`, `color`; `ruler` also `label` (e.g. `"1 cm"`) |
| `jellyfish` | `size` (bell width), `color`, `core` (glowing stomach), `mood`, `pulse` (beats/s), `rim`, `curl` (`[from, to]`, 1 = shrunk into a cyst), `curl_at`, `curl_duration` |
| `polyp` | colony of `count` stalks standing on `pos`; `buds` (`[from, to]`, grows baby jellyfish), `buds_at`, `buds_duration`, `bud_color` |
| `fish` | `size` (length), `color`, `mood`, `rim`, `mouth` (0-1 open jaw); swims right, use `to` to cross the frame |
| `dog` | curly-tailed dog facing right; `size` (body length), `color`, `coat` (pale muzzle/chest), `pose` (`sit`, `walk`, `jump`), `wag` (tail wags/s, 0 = still), `stride`, `mood`, `look`, `rim` |
| `person` | detailed human (coat, shirt, trousers, shoes); `size` (height), `color` (coat), `shirt`, `pants`, `skin`, `hair`, `hair_style` (`short`, `bob`, `bun`, `bald`), `hat`, `glasses`, `mustache`, `walk` (steps/s), `arm` (`down`, `wave`, `hug`), `mood`, `look`, `rim` |
| `train` | side-view train, nose at `pos`, cars trailing left; `size` (one car), `cars`, `color`, `band`, `lights`, `light` (0-1 window glow); use `to` + `move_at` to pull in |
| `skyline` | row of low buildings standing on `pos`, `size` wide; `count`, `height`, `color`, `windows`, `light` (share of lit windows); stack two with `depth` for parallax |
| `lamp` | street lamp `size` tall; `color` (light), `post`, `strength`, `lit` hits |
| `astronaut` | round-helmet explorer, head and shoulders; `size` (helmet width), `color` (suit), `mood`, `look`, `skin`, `visor`, `rim`, `back` (seen from behind), `lit` (light hits flood the visor and face) |
| `bolt` | branching lightning from `pos` to `to`; grows over `grow` s (or exactly until the word `grow_until`; seconds = slow motion), `ease` (power), `grown` (share already drawn when the shot opens), `branches`, `width`, `halo` (air glow colour), `flicker`, `life` (fades this many s after landing), `seed`. `"style": "ribbon"` draws the long-form look instead: a thick flat ribbon with hard alternating kinks (`turns`, `swing`), a white core inside a cyan `edge`, crackling `sparks`; `path` (list of `[x, y]` screen points) pins every kink |
| `glow_pool` | saturated pool of light whose edge breaks into stipple grain (magma, light behind clouds, bioluminescence); `size` (diameter), `color`, `strength`, `grain`, `lit` |
| `puff_mass` | cauliflower mass of many small puffs filling a `shape` (`tower`, `mound`, `column`, `blob` or a list of `[x, y]` points in units of `size`): thunderheads, ash plumes, smoke, foliage; `color`, `rim`, `light` (direction the light comes from), `count`, `puff` (puff radius), `grow` (s to rise from the bottom up), `lit` (light hits glow inside it), `glow` |
| `puff_band` | band of puffs from `pos` to `to` (cloud canyon walls, ridges, reefs, smoke trails); `size` (thickness), `color`, `inner` (lighter inner row), `dots` (bubbles on the lit edge, `false` for none), `side` (which side faces the open space) |
| `vortex` | well seen at an angle (whirlpool, storm eye, crater, accretion disc): dark `rim`, glowing bowl, bright `core`, dashed arcs orbiting at `spin` turns/s; `tilt`, `rings` |
| `storm_clouds` | cumulus mass of merged puffs, `size` wide and `size * aspect` tall; `color`, `rim` (lit tops), `glow` (light inside), `lit` (light hits flash it brighter), `count`, `seed` |
| `burst` | blast seen at an angle: bright `core`, glowing well and `rings` pulsing out (`pulse`/s), `tilt` |
| `glider` | small flapping sky creature (good in a `crowd` drifting across a wide shot) |
| `shafts` | screen-wide soft vertical light columns; `color`, `count`, `strength` |
| `flash` | full-screen light hit on its `at` word; `color`, `strength`, `rise`, `decay` (s) |
| `readout` | thin instrument readout that types on: `lines`, `color`, `text_size` |

Shots hard-cut by default. A shot may set `transition` (a name, or an object with `type` and options) to blend in
from the previous shot over its first `duration` seconds; all of these were catalogued from the long-form films:
`dissolve`, `dip` (through a dark `color`), `flash` (through white), `push` / `whip` (slide out, `direction`
`left`/`right`/`up`/`down`; `whip` is fast with motion blur), `wipe` (slanted edge, `angle`, lit edge `color`),
`iris` (circle opening from `focus`), `zoom_through` (camera dives into `focus` on the old shot and lands on the new
one; `depth`), `inset` (old shot shrinks into a card at `to` with `size`; `hold: true` keeps the card on screen),
`expand` (new shot grows out of a card at `from`), `doors` (new shot slides in as two halves) and `sweep` (a big
foreground silhouette of `color` crosses the frame and hides the cut).

Every element also takes `pos`, `at` (word it pops in on; `delay` waits that many seconds after it), `until` (word it leaves on), `to` + `move_at` +
`move_duration` (glide), `squash` (squash-and-stretch when the glide lands), `blur` (px, depth of field for
foreground/background layers; keep blurred foreground in the corners, clear of captions), `flip`, `rotate` (degrees), `pop` (scale-in; on by default only for cued elements, so a cut opens on a finished frame), `bob` (float amplitude in px), `spin` (degrees/s),
`drift` (`[vx, vy]`, steady travel in frames per second; `wrap` `[x0, x1]` loops it), `sway` (degrees of rocking, every
`sway_period` s; for plants and hanging things) and `fixed` (ignore the camera; on by default for titles). Set `"captions": false` on a scene
whose words are already on screen (the title). Measured on 11 long-form films (`reference/life.json`): a 2.5 s
window has about 3 things moving on their own (2-5), 2 of them big, travelling slowly (about 5% of the frame width per
second); about 60% of the frame moves at some point and the camera holds in about 80% of windows. So give each shot a
crowd, drift or sway besides the hero, keep drifts slow, and do not make every star and speck twinkle. Shading is hue-shifted: `darker` turns toward blue-violet and `lighter` toward warm yellow, so every colour
gets a 4-5 tone ramp instead of one flat tone. After rendering, the script is checked against the measured hook
length, sentence length and pace, and any mismatch is printed.

### Long-form look (16:9)

Set `"format": "landscape"` at the top of a spec to render 1920x1080 frames, like the long-form films, instead of a
vertical Short. Rules measured in shot-for-shot studies of their long-form videos (details in
`shorts/flat/reference/scene_studies.json`); apply each where the moment needs it, not everywhere:

- **Fill the frame on close-ups.** A reaction close-up has the head running off the top edge and the face about a
  quarter of the frame wide; a small face reads as a different, calmer shot.
- **Light is saturated and textured.** Coloured light comes in pools (`glow_pool`) whose soft edge breaks into
  stipple; grain lives inside the light, not over flat areas. Use a faint shot `grain` at most.
- **Energy is thick and angular.** Lightning, beams and cracks are flat ribbons with hard kinks (`bolt` with
  `"style": "ribbon"`); their halos stay small and faint so the shape stays crisp.
- **Masses are built from many small puffs.** Clouds, plumes and smoke are dense cauliflower shapes (`puff_mass`)
  lit from one side, not a row of big circles. Canyon walls and ridges are bands of two puff rows with a lit edge
  (`puff_band`).
- **Depth comes from a dark rim around a bright centre.** A well, eye or crater gets a near-black surround and a
  lit lip so the bright core reads as far away (`vortex`).
- **Silence before an impact.** Drop the music to nothing for about 0.5-1 s before the hit, then land the flash,
  sound, camera push and the character's reaction on the same frame (`duck`, `flash`, `camera_beats`, `lit`).

### Choreography: changes on words, camera accents and sound effects

Measured on the long films (e.g. an organ scene): inside one shot, the thing being named changes within ~0.3 s of
its word (colour, glow, expression, a small action), the camera makes a small push-in on the dramatic word, and a
sound effect lands on most of these changes (~16-81 hits a minute, median ~33). They are tools, not a formula:
use them where a line needs it, and leave calm lines calm.

- Element `beats`: a list of `{"at": word, "delay": s, ...}`. Lasting changes ease in over `fade` s and hold:
  `color`, `mood` (eyes blink through the swap), `scale`, `alpha` (dim), `glow` (a colour, `strength`; `null` to
  remove). One-off actions: `do` = `pulse` (`repeat`), `shake`, `jump`, `wobble`, `flash`, `spin`, with `amount`
  and `duration`. A crowd passes its beats to every member. Set `color` on the element for a smooth colour fade.
- Shot `camera_beats`: `{"at": word, "zoom": 1.1, "focus": [x, y], "duration": 0.8, "shake": px}` on top of the
  shot's camera; later beats ease from the previous one (`"zoom": 1` pulls back).
- Sound effects (synthesised, free): `pop`, `tick`, `whoosh`, `thump`, `heartbeat`, `zap`, `sparkle`, `glint`,
  `splash`, `riser`, `shrink`, `boom`, `swell`, `thunder`. Add `sfx` to an element (plays when it appears), a beat, a camera
  beat or a transition, or list them on the shot: `"sfx": [{"at": word, "sound": "tick", "delay": 0.2,
  "gain": -4, "pan": 0.3}]`. Element sounds pan with their position. The effects sit `sfx_under_db` (spec,
  default 6) under the voice.
- Transitions are silent unless they ask: `"transition": {"type": "whip", "sfx": "whoosh"}` for a fast physical move,
  `"swell": true` (music lift) for a chapter or time jump. Measured on 251 long-form scene changes, 43% have no
  distinct sound and quick cuts almost never do, so give most cuts none.
- Light hits: any element's `lit` list (`{"at": word, "strength", "rise", "decay", "hold", "sfx"}`) snaps up and
  decays toward `hold`; the astronaut floods with light, a bolt thickens. Measured on a lightning hit: light rises in
  ~0.6 s, then lingers for seconds.
- Silence before a hit: shot `duck` `[{"at": word, "db": -45, "fade": 0.4, "hold": 1.2, "release": 0.05}]` dips
  the music, and shot `swells` `[{"at": word}]` lifts it. Measured: the bed drops to near silence ~1.5 s before
  the biggest impact, then the hit lands with light, face, camera and sound together.
- Long camera moves: a camera beat may `offset` the view (`[dx, dy]` in frames, e.g. a tracking ride down a
  falling bolt) and end exactly on a word with `until`; `"ease": "linear"` keeps a constant speed (to follow a growing bolt). Element `depth` scales every camera move for parallax
  (`0.5` far background, `1.2` near foreground).
- Moods for faces: `happy`, `surprised`, `worried`, `sad`, `angry`, `sleep`, `dead`.

## 3D science Shorts (Blender)

`blender/energy_inside_you/` builds and renders "Energy Inside You", a silent 28 s 1080×1920 30 fps Short, in
Blender Cycles (free, GPU via OptiX/CUDA). `scene.py` creates the whole scene in Python (silhouette, cells,
atom lattice, electron clouds pushing back, E = mc², energy waves), `captions.py` burns in the top-safe-area
captions and encodes H.264 without audio.

```bash
# Blender 4.2 LTS; full render takes about 2 h on a Tesla T4
BLENDER=/path/to/blender blender/energy_inside_you/render.sh output/energy_inside_you.mp4
# Faster test: half resolution, every 10th frame, fewer samples
blender -b -P blender/energy_inside_you/scene.py -- --out /tmp/frames/ --scale 50 --step 10 --samples 16
```

## Space Shorts (code-drawn)

Each video is described by a JSON spec (e.g. `specs/my_video.json`) whose `template` picks the animation. Edit the text, facts and objects there; no code changes needed.

| Template | What it shows |
| --- | --- |
| `star_tour` | Milky Way overview, then each star system (stars, planets, orbits) with captions. |
| `size_comparison` | Objects lined up by true size while the camera zooms out. |
| `solar_motion` | One continuous shot: the Milky Way, then a zoom onto the Sun as it orbits the galaxy, pulling all 8 planets into spirals, each with a live speed arrow. |
| `solar_vortex` | Close, swooping 3D camera riding with the Sun: planets and the asteroid belt loop into spirals behind it, each planet labelled with its speed. |

```bash
pip install -r requirements.txt

# Quick half-resolution preview (~1–2 min)
python make_short.py --spec specs/my_video.json --preview

# Full 1080x1920 30 fps render -> output/my_video.mp4
python make_short.py --spec specs/my_video.json

# Check a single frame (here at 16 s) as a PNG
python make_short.py --spec specs/my_video.json --still 16 --output output/frame.png

# Render and upload as a Short (title/description/tags come from the spec's "youtube" section)
python make_short.py --spec specs/my_video.json --upload --privacy private
```

- Audio: a generated ambient track is added by default. Use `--music song.mp3` for your own track
  (looped and faded) or `--no-music` for silence. A spec with `"music": false` is
  silent unless `--music` is given, so you can add a song in the YouTube Shorts editor.
- New video: start from the minimal spec for its template in `tests/test_shorts.py`, then add `hook`, captions and a `youtube` section.
- Uploading needs `client_secrets.json` (see [YouTube Data API v3](#2-youtube-data-api-v3-oauth-credentials) below);
  no Gemini key is needed.
- Fonts: [Inter](https://rsms.me/inter/) (SIL Open Font License, `assets/fonts/OFL.txt`).

## AI video clips (Veo)

```
prompt ──► Gemini (title/description/tags) ──► Veo (video.mp4) ──► YouTube Data API v3 (upload)
```

| File | Purpose |
| --- | --- |
| `generate_video.py` | Text-to-video (or image-to-video) with Veo; polls the long-running operation and downloads the MP4. |
| `upload_video.py` | OAuth 2.0 + resumable, chunked upload to YouTube with retry/backoff. |
| `pipeline.py` | Single entry point: prompt → (optional Gemini metadata) → Veo → YouTube. |

## Setup

### 1. Gemini API key (Veo only)

1. Go to [Google AI Studio → API keys](https://aistudio.google.com/apikey) and create a key.
2. Veo requires a **paid tier** (billing enabled on the key's Google Cloud project).
3. Put it in a `.env` file in the repo root (or export it):

   ```bash
   cp .env.example .env
   # edit .env and set GEMINI_API_KEY=...
   ```

### 2. YouTube Data API v3 (OAuth credentials)

1. In the [Google Cloud Console](https://console.cloud.google.com/), create/select a project.
2. **APIs & Services → Library** → enable **YouTube Data API v3**.
3. **APIs & Services → OAuth consent screen** → choose *External*, fill in the app name/emails, and add
   your Google account under **Test users**.
4. **APIs & Services → Credentials → Create credentials → OAuth client ID** → application type **Desktop app**.
5. Download the JSON and save it in the repo root as `client_secrets.json`.

On the first upload a browser window opens to authorize the channel; the token is cached in `token.json`
(delete it to switch accounts). Both files are git-ignored.

### 3. Install dependencies

```bash
python3 -m venv .venv && source .venv/bin/activate   # optional
pip install -r requirements.txt
```

Requires Python 3.10+.

## Usage

### One command: generate + upload

```bash
python pipeline.py --prompt "cinematic drone shot over mountains at sunset" --title "Sunset Peaks"
```

- Omit `--title` (or pass `--generate-metadata`) to have Gemini write the title, description and tags from the prompt.
- YouTube Shorts: `--aspect-ratio 9:16`.
- Publish publicly: `--privacy public` (default is `private`).
- Generate only, no upload: `--skip-upload`.

```bash
python pipeline.py \
  --prompt "a hummingbird drinking nectar in slow motion, macro lens, shallow depth of field" \
  --aspect-ratio 9:16 --duration 8 --resolution 720p \
  --generate-metadata --privacy unlisted
```

### Individual steps

```bash
# Generate only
python generate_video.py --prompt "timelapse of a city at night" --duration 8 --aspect-ratio 16:9 \
  --resolution 1080p --output output/city.mp4

# Image-to-video (starting frame)
python generate_video.py --prompt "the camera slowly pushes in as leaves blow" --image frame.png

# Upload an existing file
python upload_video.py --file output/city.mp4 --title "City Nights" \
  --description "AI-generated timelapse" --tags "ai,veo,timelapse" --category 22 --privacy private
```

Run any script with `--help` for all options.

### Options

| Option | Default | Notes |
| --- | --- | --- |
| `--prompt` | *(required)* | Text prompt for Veo. |
| `--duration` | model default | Seconds. Veo 3.x supports 4, 6 or 8. |
| `--aspect-ratio` | `16:9` | `9:16` for Shorts. |
| `--resolution` | model default | `720p` or `1080p` (1080p may require 8s). |
| `--image` | – | Optional starting frame for image-to-video. |
| `--negative-prompt` | – | What to avoid. |
| `--model` | `veo-3.1-generate-preview` | Or set `VEO_MODEL`, e.g. `veo-3.1-fast-generate-preview`, `veo-3.0-generate-001`. |
| `--output` | `output/video.mp4` | Where the MP4 is saved. |
| `--title` / `--description` / `--tags` | Gemini-generated if omitted | Tags are comma-separated. |
| `--category` | `22` | YouTube category ID (22 = People & Blogs). |
| `--privacy` | `private` | `private`, `unlisted` or `public`. |

## Costs, quotas and limits

- **Veo is billed per second of generated video** and is only available on paid tiers. Check current
  [Gemini API pricing](https://ai.google.dev/gemini-api/docs/pricing) before running in a loop; the
  "fast" variants are cheaper. Generation typically takes 1–6 minutes per clip and is rate-limited per project.
- Generated videos are stored by Google for a limited time (about 2 days), so the script downloads them immediately.
  Veo output includes a SynthID watermark.
- **YouTube Data API quota:** the default is 10,000 units/day and each upload costs ~1,600 units, i.e. ~6 uploads/day.
- **Unverified OAuth apps:** videos uploaded through an API project that hasn't passed Google's
  [API audit](https://support.google.com/youtube/contact/yt_api_form) are **locked to private**, regardless of
  `--privacy`. Request an audit/quota increase to publish publicly via the API, or change visibility manually in YouTube Studio.
- While the OAuth consent screen is in *Testing* mode, refresh tokens expire after 7 days; you'll be asked to
  re-authorize (delete `token.json` if refresh fails).
