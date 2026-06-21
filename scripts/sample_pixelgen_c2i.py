import argparse
import sys
from pathlib import Path

import torch

try:
    from src.diffusers.models.transformers.transformer_jit import JiTTransformer2DModel
    from src.diffusers.models.transformers.transformer_jit_t2i import JiTTransformer2DT2IModel
except ModuleNotFoundError:
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from src.diffusers.models.transformers.transformer_jit import JiTTransformer2DModel
    from src.diffusers.models.transformers.transformer_jit_t2i import JiTTransformer2DT2IModel


def get_args():
    parser = argparse.ArgumentParser(description="Sample images with PixelGen C2I diffusers pipeline.")
    parser.add_argument("--model", type=str, required=True, help="Diffusers model directory or checkpoint path.")
    parser.add_argument("--output", type=str, default="output.png")
    parser.add_argument("--class-label", type=int, default=207)
    parser.add_argument("--num-inference-steps", type=int, default=50)
    parser.add_argument("--solver", type=str, default="heun", choices=["heun", "euler"])
    parser.add_argument("--guidance-scale", type=float, default=2.25)
    parser.add_argument("--timeshift", type=float, default=2.0)
    parser.add_argument("--from-checkpoint", action="store_true")
    return parser.parse_args()


def main():
    args = get_args()
    if args.from_checkpoint:
        from src.diffusers import PixelGenC2IPipeline
        pipeline = PixelGenC2IPipeline.from_pixelgen_checkpoint(args.model)
    else:
        from src.diffusers import PixelGenC2IPipeline
        pipeline = PixelGenC2IPipeline.from_pretrained(args.model)

    pipeline = pipeline.to("cuda" if torch.cuda.is_available() else "cpu")
    result = pipeline(
        class_labels=args.class_label,
        num_inference_steps=args.num_inference_steps,
        sampling_method=args.solver,
        guidance_scale=args.guidance_scale,
        timeshift=args.timeshift,
    )
    result.images[0].save(args.output)
    print(f"Saved image to: {args.output}")


if __name__ == "__main__":
    main()
