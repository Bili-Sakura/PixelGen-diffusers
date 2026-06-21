PixelGen / DeCo Diffusers integration
======================================

Native [Diffusers](https://github.com/huggingface/diffusers) components for PixelGen and DeCo pixel diffusion,
following the [Standard Custom Pipeline Guideline](docs/pipeline_dit.py) and the reference layout from
[DeCo-diffusers](https://github.com/Bili-Sakura/DeCo-diffusers).

```
src/diffusers/
├── models/
│   ├── autoencoders/autoencoder_deco.py
│   ├── layers/
│   └── transformers/
│       ├── transformer_deco.py
│       ├── transformer_deco_c2i.py
│       └── transformer_deco_t2i.py
├── pipelines/deco/pipeline_deco.py
└── schedulers/scheduling_deco_flow_match_euler_discrete.py
docs/
├── pipeline_dit.py
└── pipeline_stable_diffusion.py
```

Install
-------

```bash
pip install -e .
```

Scripts add `src/` to `PYTHONPATH` automatically. You can also export:

```bash
export PYTHONPATH="${PWD}/src:${PYTHONPATH}"
```

Convert a legacy Lightning checkpoint
-------------------------------------

```bash
python scripts/convert_deco_to_diffusers.py \
  --checkpoint path/to/pixelgen.ckpt \
  --output pixelgen-xl-diffusers \
  --model-size deco-xl-c2i \
  --check-load
```

Sample
------

```bash
python scripts/sample_deco.py \
  --model pixelgen-xl-diffusers \
  --class-label 207 \
  --height 256 \
  --width 256 \
  --guidance-scale 4.0
```

Python API
----------

```python
from pathlib import Path
import torch
from diffusers import DeCoPipeline

model_dir = Path("pixelgen-xl-diffusers")
pipe = DeCoPipeline.from_pretrained(
    str(model_dir),
    local_files_only=True,
    custom_pipeline=str(model_dir / "pipeline.py"),
    trust_remote_code=True,
    torch_dtype=torch.float16,
)
pipe = pipe.to("cuda")

output = pipe(class_labels=[207], num_inference_steps=50, guidance_scale=4.0)
image = output.images[0]
```

Remote Hub usage:

```python
pipe = DeCoPipeline.from_pretrained("Bili-Sakura/pixelgen-xl-diffusers")
```

Testing
-------

```bash
pip install -e ".[dev]"
pytest tests/test_deco_diffusers.py
```

Upstreaming
-----------

Copy `src/diffusers/models`, `pipelines`, and `schedulers` subtrees into the Hugging Face `diffusers` package and
register classes in the lazy import tables.
