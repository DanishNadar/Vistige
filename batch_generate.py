from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent / "src"))
sys.path.insert(0, str(Path(__file__).parent))

from src.image_utils import load_image, resize_for_generation, save_image
from src.model_profiles import MODEL_PROFILES
from src.prompt_library import GLOBAL_NEGATIVE_PROMPT, build_prompt, generation_settings


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Batch-generate immersive portfolio visuals from every image in inputs/.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input-root", default="inputs", help="Folder containing source image folders.")
    parser.add_argument("--output-root", default="outputs/portfolio-immersive", help="Folder for generated images.")
    parser.add_argument("--profile", choices=list(MODEL_PROFILES.keys()), default="quality")
    parser.add_argument("--device", default=None, help="Force device: cuda / mps / cpu.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true", help="Regenerate files that already exist.")
    parser.add_argument("--limit", type=int, default=None, help="Generate only the first N images for a quick test.")
    parser.add_argument("--negative-prompt", default=GLOBAL_NEGATIVE_PROMPT)
    parser.add_argument("--dry-run", action="store_true", help="Print planned outputs/settings without loading the model.")
    return parser.parse_args()


def iter_images(root: Path):
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            yield path


def output_path_for(source: Path, input_root: Path, output_root: Path) -> Path:
    relative = source.relative_to(input_root)
    return (output_root / relative).with_suffix(".jpg")


def main():
    args = parse_args()
    input_root = Path(args.input_root)
    output_root = Path(args.output_root)
    images = list(iter_images(input_root))
    if args.limit is not None:
        images = images[: args.limit]

    if not images:
        raise SystemExit(f"No images found under {input_root}")

    if args.dry_run:
        print(f"\nBatch source : {input_root}")
        print(f"Batch output : {output_root}")
        print(f"Images       : {len(images)}")
        print("Mode         : dry run, no model loaded, no files written\n")
        for index, source in enumerate(images, start=1):
            target = output_path_for(source, input_root, output_root)
            settings = generation_settings(source, args.profile)
            print(f"[{index}/{len(images)}] {source} -> {target}")
            print(f"  settings: {settings}")
            print(f"  prompt: {build_prompt(source)}")
        return

    from src.pipeline import ImageToImageGenerator

    profile = dict(MODEL_PROFILES[args.profile])
    generator = ImageToImageGenerator(profile=profile, device=args.device)

    print(f"\nBatch source : {input_root}")
    print(f"Batch output : {output_root}")
    print(f"Images       : {len(images)}")
    print("Privacy      : no training, no prompt sidecars, no generation manifest written\n")

    for index, source in enumerate(images, start=1):
        target = output_path_for(source, input_root, output_root)
        if target.exists() and not args.overwrite:
            print(f"[{index}/{len(images)}] Skip existing: {target}")
            continue

        settings = generation_settings(source, args.profile)
        prompt = build_prompt(source)
        image = load_image(str(source))
        image = resize_for_generation(image, max_size=int(settings["size"]))

        print(f"[{index}/{len(images)}] Generating {source} -> {target}")
        result = generator.generate(
            image=image,
            prompt=prompt,
            strength=float(settings["strength"]),
            guidance_scale=float(settings["guidance"]),
            num_inference_steps=int(settings["steps"]),
            negative_prompt=args.negative_prompt,
            seed=args.seed + index,
        )
        save_image(result, str(target))

    print("\nDone.")


if __name__ == "__main__":
    main()
