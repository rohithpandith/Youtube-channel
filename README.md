# Youtube-channel

Two ways to make videos for the channel:

1. **Space Shorts (code-drawn animation)** — `make_short.py` draws vertical 1080×1920 astronomy animations
   (galaxy tours, star systems, planet size comparisons) with exact labels and facts. Free, no API key needed.
2. **AI video clips (Veo)** — `pipeline.py` generates realistic 4–8 s clips with Google's Veo model (paid Gemini API).

Both can upload straight to YouTube.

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

Each video is described by a JSON spec in `specs/`. Edit the text, facts and objects there; no code changes needed.

| Spec | Template | What it shows |
| --- | --- | --- |
| `specs/milky_way_tour.json` | `star_tour` | Milky Way overview, then each star system (stars, planets, orbits) with captions. |
| `specs/planet_sizes.json` | `size_comparison` | Objects lined up by true size while the camera zooms out. |
| `specs/solar_motion.json` | `solar_motion` | One continuous shot: the Milky Way, then a zoom onto the Sun as it orbits the galaxy, pulling all 8 planets into spirals, each with a live speed arrow. |
| `specs/solar_vortex.json` | `solar_vortex` | Close, swooping 3D camera riding with the Sun: planets and the asteroid belt loop into spirals behind it, each planet labelled with its speed. |

```bash
pip install -r requirements.txt

# Quick half-resolution preview (~1–2 min)
python make_short.py --spec specs/milky_way_tour.json --preview

# Full 1080x1920 30 fps render -> output/milky_way_tour.mp4
python make_short.py --spec specs/milky_way_tour.json

# Check a single frame (here at 16 s) as a PNG
python make_short.py --spec specs/milky_way_tour.json --still 16 --output output/frame.png

# Render and upload as a Short (title/description/tags come from the spec's "youtube" section)
python make_short.py --spec specs/planet_sizes.json --upload --privacy private
```

- Audio: a generated ambient track is added by default. Use `--music song.mp3` for your own track
  (looped and faded) or `--no-music` for silence. A spec with `"music": false` (e.g. `solar_vortex`) is
  silent unless `--music` is given, so you can add a song in the YouTube Shorts editor.
- New video: copy a spec, change `hook`, captions, `systems`/`objects` and the `youtube` section.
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
