import argparse
import sys
import os

# Make src/ importable when running from the project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
sys.path.insert(0, os.path.dirname(__file__))

import config
from src.model_profiles import MODEL_PROFILES
from src.image_utils import load_image, resize_for_generation, save_image
from src.pipeline import ImageToImageGenerator


def parse_args():
    parser = argparse.ArgumentParser(
        description="Image-to-image generation using Stable Diffusion XL.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", required=True, help="Path to the source image.")
    parser.add_argument("--prompt", required=True, help="Text prompt describing the desired output.")
    parser.add_argument(
        "--output",
        default=None,
        help="Path to save the generated image. Defaults to <DEFAULT_OUTPUT_DIR>/generated.png",
    )
    parser.add_argument(
        "--profile",
        choices=list(MODEL_PROFILES.keys()),
        default=config.DEFAULT_PROFILE,
        help="Model profile to use.",
    )
    parser.add_argument("--model-id", default=None, help="Override the model ID from the profile.")
    parser.add_argument("--strength", type=float, default=None, help="Denoising strength (0.0–1.0).")
    parser.add_argument("--guidance", type=float, default=None, help="Guidance scale.")
    parser.add_argument("--steps", type=int, default=None, help="Number of inference steps.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility.")
    parser.add_argument("--size", type=int, default=None, help="Max image dimension (longest side).")
    parser.add_argument("--negative-prompt", default=None, help="Negative prompt.")
    parser.add_argument("--device", default=None, help="Force device: cuda / mps / cpu.")
    return parser.parse_args()


def main():
    args = parse_args()

    # Build effective profile by merging defaults with CLI overrides
    profile = dict(MODEL_PROFILES[args.profile])

    if args.model_id:
        profile["model_id"] = args.model_id

    strength = args.strength if args.strength is not None else profile["default_strength"]
    guidance = args.guidance if args.guidance is not None else profile["default_guidance"]
    steps = args.steps if args.steps is not None else profile["default_steps"]
    size = args.size if args.size is not None else profile["default_size"]
    seed = args.seed if args.seed is not None else config.DEFAULT_SEED
    output = args.output or os.path.join(config.DEFAULT_OUTPUT_DIR, "generated.png")

    print("\n=== Image Inspiration Generator ===")
    print(f"  Profile       : {args.profile}")
    print(f"  Model         : {profile['model_id']}")
    print(f"  Input         : {args.input}")
    print(f"  Output        : {output}")
    print(f"  Strength      : {strength}")
    print(f"  Guidance      : {guidance}")
    print(f"  Steps         : {steps}")
    print(f"  Size (max)    : {size}")
    print(f"  Seed          : {seed}")
    print(f"  Prompt        : {args.prompt}")
    if args.negative_prompt:
        print(f"  Neg. Prompt   : {args.negative_prompt}")
    print()

    # Load and resize source image
    source_image = load_image(args.input)
    source_image = resize_for_generation(source_image, max_size=size)
    print(f"Source image resized to: {source_image.size[0]}x{source_image.size[1]}")

    # Load generator and run
    generator = ImageToImageGenerator(profile=profile, device=args.device)
    result = generator.generate(
        image=source_image,
        prompt=args.prompt,
        strength=strength,
        guidance_scale=guidance,
        num_inference_steps=steps,
        negative_prompt=args.negative_prompt,
        seed=seed,
    )

    save_image(result, output)
    print(f"\nDone. Output saved to: {output}")


if __name__ == "__main__":
    main()
