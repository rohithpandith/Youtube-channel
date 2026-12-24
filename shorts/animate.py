"""Turn a scene image into a short animated clip with the open Wan 2.2 TI2V-5B model (free, runs locally on a GPU).

Fits a 16 GB T4: the text encoder runs first and is freed, then the video model runs in fp16.
"""

import gc
import os
from pathlib import Path

DEFAULT_MODEL = os.environ.get("ANIMATE_MODEL", "Wan-AI/Wan2.2-TI2V-5B-Diffusers")
NEGATIVE = ("static, frozen, still image, blurry, distorted face, deformed hands, extra limbs, morphing, text, "
            "letters, watermark, subtitles, low quality, flicker, jitter")
STYLE = "Smooth, lively 3D cartoon animation, expressive character acting, stable consistent characters."


def cover_crop(image, width: int, height: int):
    """Crop the image to the target aspect ratio (no stretching), then resize."""
    from PIL import Image

    iw, ih = image.size
    target = width / height
    if iw / ih > target:
        cw = round(ih * target)
        image = image.crop(((iw - cw) // 2, 0, (iw - cw) // 2 + cw, ih))
    else:
        ch = round(iw / target)
        image = image.crop((0, (ih - ch) // 2, iw, (ih - ch) // 2 + ch))
    return image.resize((width, height), Image.LANCZOS)


class Animator:
    def __init__(self, model: str = DEFAULT_MODEL, width: int = 480, height: int = 832, frames: int = 81,
                 steps: int = 30, guidance: float = 5.0, seed: int = 0):
        self.model, self.width, self.height = model, width, height
        self.frames, self.steps, self.guidance, self.seed = frames, steps, guidance, seed

    def run(self, jobs: list[tuple[Path, str, Path]]):
        """jobs: (image, motion prompt, output mp4). Loads the models once for the whole batch."""
        import torch
        from diffusers import AutoencoderKLWan, WanImageToVideoPipeline
        from diffusers.utils import export_to_video
        from PIL import Image
        from transformers import AutoTokenizer, UMT5EncoderModel

        if not torch.cuda.is_available():
            raise SystemExit("Animating scenes needs an NVIDIA GPU (16 GB is enough).")
        # Create the cuSOLVER handle before the weights fill the card; the scheduler needs it later.
        torch.linalg.solve(torch.eye(2, device="cuda"), torch.ones(2, device="cuda"))

        tok = AutoTokenizer.from_pretrained(self.model, subfolder="tokenizer")
        te = UMT5EncoderModel.from_pretrained(self.model, subfolder="text_encoder", torch_dtype=torch.float16).to("cuda")

        def encode(text):
            ids = tok([text], padding="max_length", max_length=512, truncation=True, return_tensors="pt")
            with torch.no_grad():
                emb = te(ids.input_ids.cuda(), ids.attention_mask.cuda()).last_hidden_state
            emb[:, int(ids.attention_mask.sum()):] = 0
            return emb.cpu()

        negative = encode(NEGATIVE)
        prompts = [encode(f"{motion} {STYLE}") for _, motion, _ in jobs]
        del te
        gc.collect()
        torch.cuda.empty_cache()

        vae = AutoencoderKLWan.from_pretrained(self.model, subfolder="vae", torch_dtype=torch.float16)
        pipe = WanImageToVideoPipeline.from_pretrained(self.model, vae=vae, text_encoder=None, tokenizer=None,
                                                       torch_dtype=torch.float16).to("cuda")
        pipe.vae.enable_tiling()
        for (image, _, out), emb in zip(jobs, prompts):
            print(f"Animating {image} -> {out}", flush=True)
            frame = cover_crop(Image.open(image).convert("RGB"), self.width, self.height)
            video = pipe(image=frame, prompt_embeds=emb.cuda(), negative_prompt_embeds=negative.cuda(), height=self.height,
                         width=self.width, num_frames=self.frames, num_inference_steps=self.steps,
                         guidance_scale=self.guidance, generator=torch.Generator("cuda").manual_seed(self.seed)).frames[0]
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_name(out.stem + ".partial.mp4")
            export_to_video(video, str(tmp), fps=24)
            tmp.replace(out)
