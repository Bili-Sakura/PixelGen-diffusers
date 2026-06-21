import os
import argparse

import gradio as gr
import torch
from huggingface_hub import snapshot_download

from src.pipelines.pipeline_pixgen_t2i import PixelGenT2IPipeline


class GradioPipeline:
    r"""
    Thin Gradio wrapper around [`PixelGenT2IPipeline`] that preserves the demo UI surface.
    """

    def __init__(self, pipe: PixelGenT2IPipeline):
        self.pipe = pipe
        if hasattr(self.pipe.text_encoder, "compile"):
            self.pipe.text_encoder.compile()

    @torch.no_grad()
    @torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    def __call__(
        self,
        y: str,
        neg_prompt: str,
        num_images: int,
        seed: int,
        image_height: int,
        image_width: int,
        num_steps: int,
        guidance: float,
        timeshift: float,
        order: int,
    ):
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        output = self.pipe(
            prompt=y,
            negative_prompt=neg_prompt,
            num_images_per_prompt=int(num_images),
            height=int(image_height),
            width=int(image_width),
            num_inference_steps=int(num_steps),
            guidance_scale=float(guidance),
            timeshift=float(timeshift),
            order=int(order),
            generator=generator,
            return_trajectories=True,
        )
        return output.images, output.trajectories or []


def resolve_checkpoint_path(ckpt_path: str, model_id: str) -> str:
    if os.path.isdir(ckpt_path):
        candidate = os.path.join(ckpt_path, "model.ckpt")
        if os.path.exists(candidate):
            return candidate
        return ckpt_path
    if not os.path.exists(ckpt_path):
        snapshot_download(repo_id=model_id, local_dir=ckpt_path)
        return os.path.join(ckpt_path, "model.ckpt")
    return ckpt_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs_t2i/sft_res512.yaml")
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--model_id", type=str, default="MCG-NJU/PixNerd-XXL-P16-T2I")
    parser.add_argument("--ckpt_path", type=str, default="models")
    args = parser.parse_args()

    ckpt_path = resolve_checkpoint_path(args.ckpt_path, args.model_id)
    pipe = PixelGenT2IPipeline.from_config_and_checkpoint(
        config_path=args.config,
        checkpoint_path=ckpt_path,
        device="cuda",
        dtype=torch.bfloat16,
    )
    pipeline = GradioPipeline(pipe)

    with gr.Blocks() as demo:
        with gr.Row():
            with gr.Column(scale=1):
                num_steps = gr.Slider(minimum=1, maximum=100, step=1, label="num steps", value=25)
                guidance = gr.Slider(minimum=0.1, maximum=10.0, step=0.1, label="CFG", value=4.0)
                image_height = gr.Slider(minimum=128, maximum=1024, step=32, label="image height", value=512)
                image_width = gr.Slider(minimum=128, maximum=1024, step=32, label="image width", value=512)
                num_images = gr.Slider(minimum=1, maximum=4, step=1, label="num images", value=4)
                label = gr.Textbox(label="positive prompt", value="A beautiful woman.")
                neg_label = gr.Textbox(label="negative prompt", value="Unrealistic, JPEG artifacts.")
                seed = gr.Slider(minimum=0, maximum=1000000, step=1, label="seed", value=0)
                timeshift = gr.Slider(minimum=0.1, maximum=5.0, step=0.1, label="timeshift", value=3.0)
                order = gr.Slider(minimum=1, maximum=4, step=1, label="order", value=2)
            with gr.Column(scale=2):
                btn = gr.Button("Generate")
                output_sample = gr.Gallery(label="Images", columns=2, rows=2)
            with gr.Column(scale=2):
                output_trajs = gr.Gallery(label="Trajs of Diffusion", columns=2, rows=2)

        btn.click(
            fn=pipeline,
            inputs=[
                label,
                neg_label,
                num_images,
                seed,
                image_height,
                image_width,
                num_steps,
                guidance,
                timeshift,
                order,
            ],
            outputs=[output_sample, output_trajs],
        )

    demo.launch(share=True, server_name="0.0.0.0", server_port=23231)
