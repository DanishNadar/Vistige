# Image Inspiration Generator

Transform any source image into a new generated image using a text prompt.  
`source image + prompt → new generated image`

This is a clean image-to-image generation MVP built on Hugging Face Diffusers and Stable Diffusion XL.  
It is not a photo-retouching tool. It is not an identity-preservation system.  
The source image acts as visual inspiration. The prompt describes what the output should look like.

---

## Project structure

```
image-inspiration-generator/
├── generate_image.py       # CLI entry point
├── config.py               # Environment variable loading
├── requirements.txt
├── .env.example
├── inputs/                 # Place source images here
├── outputs/                # Generated images saved here
└── src/
    ├── __init__.py
    ├── pipeline.py         # ImageToImageGenerator class
    ├── image_utils.py      # Load / resize / save helpers
    └── model_profiles.py   # Model profile definitions
```

---

## Setup

### 1. Create and activate a virtual environment

```bash
python -m venv venv

# macOS / Linux
source venv/bin/activate

# Windows
venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

> For GPU support install the CUDA-enabled PyTorch build first:
> ```bash
> pip install torch --index-url https://download.pytorch.org/whl/cu121
> ```
> Then run `pip install -r requirements.txt`.

### 3. Configure environment variables

```bash
cp .env.example .env
```

Open `.env` and fill in your values:

```
HF_TOKEN=hf_your_token_here
DEFAULT_PROFILE=quality
DEFAULT_OUTPUT_DIR=outputs
DEFAULT_SEED=42
```

### 4. Hugging Face token

Some models require you to accept their license on the Hugging Face website before downloading.  
You can get a token at <https://huggingface.co/settings/tokens>.  
Set it in `.env` as `HF_TOKEN=hf_...` or run:

```bash
huggingface-cli login
```

---

## Usage

### Batch portfolio generation

Use this to turn every image in `inputs/` into a more immersive portfolio visual:

```bash
DO_NOT_TRACK=1 HF_HUB_DISABLE_TELEMETRY=1 DISABLE_TELEMETRY=1 \
python batch_generate.py \
  --input-root ./inputs \
  --output-root ./outputs/portfolio-immersive \
  --profile quality \
  --seed 42 \
  --overwrite
```

For a fast smoke test:

```bash
DO_NOT_TRACK=1 HF_HUB_DISABLE_TELEMETRY=1 DISABLE_TELEMETRY=1 \
python batch_generate.py \
  --input-root ./inputs \
  --output-root ./outputs/portfolio-preview \
  --profile turbo \
  --limit 3 \
  --overwrite
```

To preview the prompts and settings without loading the model:

```bash
python batch_generate.py \
  --input-root ./inputs \
  --output-root ./outputs/portfolio-immersive \
  --profile quality \
  --dry-run
```

The batch runner uses lower strength for identity/vehicle photos and higher
strength for text-card placeholder images so those cards become visual scenes
instead of preserving readable text. It does not train a model, upload your
images for training, or write a prompt/history manifest. It only saves generated
image files under the output folder you choose. Hugging Face/Diffusers may still
cache downloaded model files locally so the model can run again without
re-downloading.

### Quality profile (SDXL base — best output quality)

```bash
python generate_image.py \
  --input ./inputs/source.png \
  --prompt "Create a cinematic, professional portfolio image inspired by this photo with better lighting, depth, realism, and visual appeal." \
  --output ./outputs/result.png \
  --profile quality \
  --strength 0.55 \
  --guidance 7 \
  --steps 30 \
  --seed 42
```

### Turbo profile (SDXL Turbo — fast preview)

```bash
python generate_image.py \
  --input ./inputs/source.png \
  --prompt "Create a polished cinematic version inspired by this photo." \
  --output ./outputs/preview.png \
  --profile turbo \
  --strength 0.50 \
  --steps 3 \
  --seed 42
```

### All CLI arguments

| Argument           | Required | Default                      | Description                              |
|--------------------|----------|------------------------------|------------------------------------------|
| `--input`          | Yes      | —                            | Path to source image                     |
| `--prompt`         | Yes      | —                            | Text prompt for the generated image      |
| `--output`         | No       | `outputs/generated.png`      | Path to save the result                  |
| `--profile`        | No       | `quality`                    | `quality` or `turbo`                     |
| `--model-id`       | No       | from profile                 | Override the Hugging Face model ID       |
| `--strength`       | No       | from profile                 | Denoising strength 0.0–1.0               |
| `--guidance`       | No       | from profile                 | Guidance scale                           |
| `--steps`          | No       | from profile                 | Number of inference steps                |
| `--seed`           | No       | `DEFAULT_SEED` from `.env`   | Random seed for reproducibility          |
| `--size`           | No       | from profile                 | Max dimension (longest side, px)         |
| `--negative-prompt`| No       | —                            | What to avoid in the output              |
| `--device`         | No       | auto-detected                | Force `cuda`, `mps`, or `cpu`            |

---

## Model profiles

### `quality` — SDXL Base 1.0

- Model: `stabilityai/stable-diffusion-xl-base-1.0`
- Resolution: 1024×1024
- Recommended for final, high-quality outputs.
- Slower; requires more VRAM (≥8 GB recommended).

### `turbo` — SDXL Turbo

- Model: `stabilityai/sdxl-turbo`
- Resolution: 768×768
- Designed for fast iteration and previewing ideas.
- Very fast (3–4 steps); lower output quality than the quality profile.
- **Use `--guidance 0` with this profile** (built-in default).

---

## Tuning parameters

### Strength (`--strength`)

Controls how much the model departs from the source image.

| Range        | Effect                                              |
|--------------|-----------------------------------------------------|
| `0.25–0.40`  | Output stays close to source; subtle changes only   |
| `0.45–0.65`  | Balanced — source visible but prompt shapes result  |
| `0.70–0.90`  | Strong creative transformation; source is reference |

### Guidance scale (`--guidance`)

Controls how strictly the model follows the prompt.

- Quality profile: `6.0–8.0` is a good starting range.
- Turbo profile: always use `0.0` (distilled model; guidance > 0 degrades quality).

### Steps (`--steps`)

- Quality profile: `25–40` for best results.
- Turbo profile: `1–4` (3 is the sweet spot).

---

## Prompt template

Use this reusable template as a starting point:

> "Generate a new image inspired by the source photo. Keep the main visual idea from the image, but improve the style, lighting, depth, realism, and overall visual appeal. Follow this instruction: [USER INSTRUCTION]."

Example:

> "Generate a new image inspired by the source photo. Keep the main visual idea from the image, but improve the style, lighting, depth, realism, and overall visual appeal. Follow this instruction: Make it look like a cinematic movie still with dramatic golden-hour lighting."

---

## Switching models

Pass `--profile turbo` or `--profile quality` to switch between the two built-in profiles.  
To use any other Hugging Face model, pass `--model-id your/model-id` alongside either profile  
(the profile still provides default strength/guidance/steps unless you override them too).

---

## Troubleshooting

**CUDA out of memory**
Lower `--size` (e.g. `--size 768` for quality, `--size 512` for turbo), or add `--device cpu` as a fallback.

**CPU is very slow**
SDXL on CPU can take 10–30 minutes per image. Use the `turbo` profile with `--steps 3` for faster CPU runs, or use a GPU.

**Model requires Hugging Face access**
Some gated models require you to accept their license at <https://huggingface.co/>. Set `HF_TOKEN` in `.env`.

**Output changes too much / source image ignored**
Lower `--strength` (try `0.35–0.45`).

**Output ignores the prompt**
Raise `--strength` slightly (try `0.60–0.70`) or make the prompt more specific and descriptive.

**Turbo output looks bad with guidance > 0**
SDXL Turbo is a distilled model and must use `--guidance 0`. Any positive value will degrade quality.
