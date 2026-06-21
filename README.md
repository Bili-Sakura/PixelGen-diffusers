# PixelGen Diffusers

Native [diffusers](https://github.com/huggingface/diffusers) integration for [PixelGen](https://arxiv.org/abs/2602.02493), following the same migration pattern as [JiT-diffusers](https://github.com/Bili-Sakura/JiT-diffusers).

## Package layout

- `src/diffusers/models/transformers/transformer_jit.py`: `JiTTransformer2DModel` for class-conditional ImageNet generation.
- `src/diffusers/models/transformers/transformer_jit_t2i.py`: `JiTTransformer2DT2IModel` for text-to-image generation.
- `src/diffusers/models/autoencoders/autoencoder_pixel.py`: `PixelAutoencoder` identity pixel autoencoder.
- `src/diffusers/schedulers/scheduling_pixelgen.py`: `PixelGenScheduler` with Euler, Heun, and Adam-LM flow-matching solvers.
- `src/diffusers/pipelines/pixelgen/pipeline_pixelgen_c2i.py`: `PixelGenC2IPipeline` for class-to-image.
- `src/diffusers/pipelines/pixelgen/pipeline_pixelgen_t2i.py`: `PixelGenT2IPipeline` for text-to-image.
- `scripts/convert_pixelgen_to_diffusers.py`: converts legacy Lightning checkpoints to diffusers model directories.
- `scripts/sample_pixelgen_c2i.py`: single-image C2I sampling script.

## Install

```bash
pip install -e .
```

## Convert a checkpoint

```bash
# Class-to-image (ImageNet)
python scripts/convert_pixelgen_to_diffusers.py \
  --checkpoint_path ckpts/PixelGen_XL_160ep.ckpt \
  --output_dir pixelgen-xl-diffusers \
  --task c2i \
  --model_type PixelGen-XL/16 \
  --safe_serialization

# Text-to-image
python scripts/convert_pixelgen_to_diffusers.py \
  --checkpoint_path ckpts/PixelGen_XXL_T2I.ckpt \
  --output_dir pixelgen-xxl-t2i-diffusers \
  --task t2i \
  --model_type PixelGen-XXL/16-T2I \
  --safe_serialization
```

## Sample (C2I)

```bash
python scripts/sample_pixelgen_c2i.py \
  --model pixelgen-xl-diffusers \
  --output demo.png \
  --class-label 207 \
  --num-inference-steps 50 \
  --solver heun \
  --guidance-scale 2.25 \
  --timeshift 2.0
```

Or directly from a Lightning checkpoint:

```bash
python scripts/sample_pixelgen_c2i.py \
  --model ckpts/PixelGen_XL_160ep.ckpt \
  --from-checkpoint \
  --output demo.png \
  --class-label 207
```

## Python API

```python
from src.diffusers import PixelGenC2IPipeline, PixelGenT2IPipeline

# Class-to-image
pipe = PixelGenC2IPipeline.from_pixelgen_checkpoint("ckpts/PixelGen_XL_160ep.ckpt")
pipe = pipe.to("cuda")
images = pipe(class_labels=207, guidance_scale=2.25, num_inference_steps=50, timeshift=2.0).images

# Text-to-image
pipe = PixelGenT2IPipeline.from_pixelgen_checkpoint("ckpts/PixelGen_XXL_T2I.ckpt")
pipe = pipe.to("cuda")
images = pipe(prompt="A beautiful landscape.", guidance_scale=4.0, num_inference_steps=25).images
```

## Gradio demo (T2I)

```bash
python app.py --ckpt_path ./ckpts/PixelGen_XXL_T2I.ckpt
```

## Notes

- This repository is intended for diffusers integration, inference, and checkpoint conversion workflows.
- For direct upstreaming, copy files under `src/diffusers` into matching paths in `huggingface/diffusers` and register lazy imports there.

## Citation

```bibtex
@article{ma2026pixelgen,
  title={PixelGen: Improving Pixel Diffusion with Perceptual Loss},
  author={Zehong Ma and Ruihan Xu and Shiliang Zhang},
  year={2026},
  eprint={2602.02493},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2602.02493},
}
```
