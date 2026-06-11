from __future__ import annotations

import torch
from diffusers import AutoPipelineForImage2Image
from PIL import Image

from config import HF_TOKEN


class ImageToImageGenerator:
    def __init__(self, profile: dict, device: str | None = None):
        self.profile = profile
        self.device = device or self._detect_device()
        self.dtype = self._select_dtype()
        self.pipe = self._load_pipeline()

    # ------------------------------------------------------------------
    # Setup helpers
    # ------------------------------------------------------------------

    def _detect_device(self) -> str:
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def _select_dtype(self) -> torch.dtype:
        if self.device == "cuda":
            return torch.float16
        # MPS has incomplete float16 support in some diffusers versions; use float32
        return torch.float32

    def _load_pipeline(self):
        model_id = self.profile["model_id"]
        kwargs = {
            "torch_dtype": self.dtype,
            "use_safetensors": True,
        }
        if HF_TOKEN:
            kwargs["token"] = HF_TOKEN

        print(f"Loading model: {model_id}  |  device: {self.device}  |  dtype: {self.dtype}")
        pipe = AutoPipelineForImage2Image.from_pretrained(model_id, **kwargs)
        pipe = pipe.to(self.device)

        # Memory optimisations
        if hasattr(pipe, "enable_attention_slicing"):
            pipe.enable_attention_slicing()
        if hasattr(pipe, "enable_vae_slicing"):
            pipe.enable_vae_slicing()

        # xformers is optional — skip silently if not installed
        try:
            pipe.enable_xformers_memory_efficient_attention()
            print("xformers memory-efficient attention enabled.")
        except Exception:
            pass

        return pipe

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------

    def generate(
        self,
        image: Image.Image,
        prompt: str,
        strength: float,
        guidance_scale: float,
        num_inference_steps: int,
        negative_prompt: str | None = None,
        seed: int | None = None,
    ) -> Image.Image:
        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(seed)

        call_kwargs: dict = dict(
            prompt=prompt,
            image=image,
            strength=strength,
            guidance_scale=guidance_scale,
            num_inference_steps=num_inference_steps,
            generator=generator,
        )
        if negative_prompt:
            call_kwargs["negative_prompt"] = negative_prompt

        result = self.pipe(**call_kwargs)
        return result.images[0]
