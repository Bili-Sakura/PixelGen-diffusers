import argparse
import json
import sys
from pathlib import Path

import torch

try:
    from src.diffusers import PixelGenC2IPipeline, PixelGenScheduler, PixelGenT2IPipeline
    from src.diffusers.models.transformers.transformer_jit import JIT_PRESET_CONFIGS, JiTTransformer2DModel
    from src.diffusers.models.transformers.transformer_jit_t2i import JiTTransformer2DT2IModel
except ModuleNotFoundError:
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from src.diffusers import PixelGenC2IPipeline, PixelGenScheduler, PixelGenT2IPipeline
    from src.diffusers.models.transformers.transformer_jit import JIT_PRESET_CONFIGS, JiTTransformer2DModel
    from src.diffusers.models.transformers.transformer_jit_t2i import JiTTransformer2DT2IModel


def get_args():
    parser = argparse.ArgumentParser(description="Convert PixelGen Lightning checkpoints to diffusers format.")
    parser.add_argument("--checkpoint_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--task", type=str, default="c2i", choices=["c2i", "t2i"])
    parser.add_argument("--model_type", type=str, default="PixelGen-XL/16")
    parser.add_argument("--weights_prefix", type=str, default="ema_denoiser.")
    parser.add_argument("--safe_serialization", action="store_true")
    parser.add_argument("--scheduler_solver", type=str, default="heun", choices=["heun", "euler", "adam_lm"])
    parser.add_argument("--timeshift", type=float, default=2.0)
    return parser.parse_args()


def main():
    args = get_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.task == "c2i":
        transformer, metadata = JiTTransformer2DModel.from_pixelgen_checkpoint(
            args.checkpoint_path,
            weights_prefix=args.weights_prefix,
            model_type=args.model_type,
        )
        scheduler = PixelGenScheduler(solver=args.scheduler_solver, timeshift=args.timeshift)
        transformer.save_pretrained(output_dir / "transformer", safe_serialization=args.safe_serialization)
        scheduler.save_pretrained(output_dir / "scheduler")
        pipeline = PixelGenC2IPipeline(transformer=transformer, scheduler=scheduler)
    else:
        transformer, metadata = JiTTransformer2DT2IModel.from_pixelgen_checkpoint(
            args.checkpoint_path,
            weights_prefix=args.weights_prefix,
            model_type=args.model_type,
        )
        scheduler = PixelGenScheduler(solver="adam_lm", timeshift=args.timeshift)
        transformer.save_pretrained(output_dir / "transformer", safe_serialization=args.safe_serialization)
        scheduler.save_pretrained(output_dir / "scheduler")
        pipeline = PixelGenT2IPipeline.from_pixelgen_checkpoint(args.checkpoint_path, model_type=args.model_type)

    pipeline.save_pretrained(output_dir, safe_serialization=args.safe_serialization)

    conversion_metadata = {
        "source_checkpoint": str(args.checkpoint_path),
        "task": args.task,
        "model_type": args.model_type,
        "weights_prefix": args.weights_prefix,
        "known_presets": list(JIT_PRESET_CONFIGS.keys()),
        **metadata,
    }
    with (output_dir / "conversion_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(conversion_metadata, f, indent=2, default=str)

    print(f"Saved diffusers model to: {output_dir}")


if __name__ == "__main__":
    main()
