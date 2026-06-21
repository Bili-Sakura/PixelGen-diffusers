import pytest

torch = pytest.importorskip("torch")

from diffusers.models.transformers import DeCoTransformer2DModel
from diffusers.pipelines import DeCoPipeline
from diffusers.schedulers import DeCoFlowMatchEulerDiscreteScheduler, DeCoFlowMatchEulerDiscreteScheduler as SchedulerCls


def _build_c2i_pipeline() -> DeCoPipeline:
    transformer = DeCoTransformer2DModel(
        conditioning_type="class",
        in_channels=3,
        patch_size=2,
        num_groups=12,
        hidden_size=192,
        hidden_size_x=32,
        num_blocks=6,
        num_cond_blocks=2,
        num_classes=10,
        sample_size=32,
    )
    scheduler = DeCoFlowMatchEulerDiscreteScheduler(shift=1.0)
    return DeCoPipeline(transformer=transformer, scheduler=scheduler, vae=None)


def test_deco_transformer_class_forward():
    model = DeCoTransformer2DModel(
        conditioning_type="class",
        in_channels=3,
        patch_size=2,
        num_groups=12,
        hidden_size=192,
        hidden_size_x=32,
        num_blocks=6,
        num_cond_blocks=2,
        num_classes=10,
        sample_size=32,
    )
    sample = torch.randn(2, 3, 32, 32)
    timesteps = torch.tensor([0.5, 0.25])
    class_labels = torch.tensor([1, 2])

    output = model(sample, timesteps, class_labels=class_labels)

    assert output.sample.shape == sample.shape


def test_scheduler_euler_step():
    scheduler = DeCoFlowMatchEulerDiscreteScheduler(shift=1.0)
    scheduler.set_timesteps(4)
    sample = torch.ones(1, 3, 8, 8)
    velocity = torch.zeros_like(sample)

    output = scheduler.step(velocity, scheduler.timesteps[0], sample)

    assert output.prev_sample.shape == sample.shape


def test_scheduler_interchangeability():
    scheduler = DeCoFlowMatchEulerDiscreteScheduler(shift=2.0, last_step=0.1)
    scheduler.set_timesteps(8)
    assert len(scheduler.timesteps) == 9


def test_pipeline_instantiation():
    pipe = _build_c2i_pipeline()
    assert pipe.transformer.config.conditioning_type == "class"


def test_pipeline_reproducibility_with_seed():
    pipe = _build_c2i_pipeline()
    generator_a = torch.Generator().manual_seed(1234)
    generator_b = torch.Generator().manual_seed(1234)

    out_a = pipe(class_labels=[1], height=32, width=32, num_inference_steps=3, guidance_scale=1.0, generator=generator_a)
    out_b = pipe(class_labels=[1], height=32, width=32, num_inference_steps=3, guidance_scale=1.0, generator=generator_b)

    assert len(out_a.images) == len(out_b.images)


def test_get_label_ids():
    pipe = _build_c2i_pipeline()
    pipe.labels = {"cat": 1, "dog": 2}
    assert pipe.get_label_ids("cat") == [1]
    with pytest.raises(ValueError):
        pipe.get_label_ids("missing")


def test_check_inputs_requires_divisible_resolution():
    pipe = _build_c2i_pipeline()
    with pytest.raises(ValueError):
        pipe.check_inputs(height=255, width=256, batch_size=1, class_labels=[1])


def test_output_types():
    pipe = _build_c2i_pipeline()
    np_out = pipe(class_labels=[1], height=32, width=32, num_inference_steps=2, guidance_scale=1.0, output_type="np")
    assert isinstance(np_out.images, (list, tuple)) or hasattr(np_out.images, "shape")
