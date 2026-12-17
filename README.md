# Youtube-channel

Generate AI videos with Google's **Veo** model (Gemini API) and upload them to YouTube with one command.

```
prompt ──► Gemini (title/description/tags) ──► Veo (video.mp4) ──► YouTube Data API v3 (upload)
```

| File | Purpose |
| --- | --- |
| `generate_video.py` | Text-to-video (or image-to-video) with Veo; polls the long-running operation and downloads the MP4. |
| `upload_video.py` | OAuth 2.0 + resumable, chunked upload to YouTube with retry/backoff. |
| `pipeline.py` | Single entry point: prompt → (optional Gemini metadata) → Veo → YouTube. |

## Setup

### 1. Gemini API key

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
