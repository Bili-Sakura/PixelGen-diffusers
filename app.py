import argparse
import os

import gradio as gr
import torch
from huggingface_hub import snapshot_download

from src.diffusers import PixelGenT2IPipeline


def load_pipeline(ckpt_path: str, model_id: str, text_encoder_path: str) -> PixelGenT2IPipeline:
    if not os.path.exists(ckpt_path):
        snapshot_download(repo_id=model_id, local_dir=ckpt_path)
        ckpt_path = os.path.join(ckpt_path, "model.ckpt")

    pipeline = PixelGenT2IPipeline.from_pixelgen_checkpoint(
        ckpt_path,
        text_encoder_path=text_encoder_path,
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return pipeline.to(device)


def build_demo(pipeline: PixelGenT2IPipeline):
    @torch.inference_mode()
    @torch.autocast(device_type="cuda" if torch.cuda.is_available() else "cpu", dtype=torch.bfloat16)
    def generate(
        prompt,
        negative_prompt,
        num_images,
        seed,
        image_height,
        image_width,
        num_steps,
        guidance,
        timeshift,
        order,
    ):
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        result = pipeline(
            prompt=[prompt] * int(num_images),
            negative_prompt=negative_prompt,
            height=int(image_height),
            width=int(image_width),
            num_inference_steps=int(num_steps),
            guidance_scale=float(guidance),
            timeshift=float(timeshift),
            adam_lm_order=int(order),
            generator=generator,
        )
        return result.images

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

        btn.click(
            fn=generate,
            inputs=[label, neg_label, num_images, seed, image_height, image_width, num_steps, guidance, timeshift, order],
            outputs=[output_sample],
        )
    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", type=str, default="MCG-NJU/PixNerd-XXL-P16-T2I")
    parser.add_argument("--ckpt_path", type=str, default="models")
    parser.add_argument("--text_encoder_path", type=str, default="Qwen/Qwen3-1.7B")
    parser.add_argument("--server_port", type=int, default=23231)
    args = parser.parse_args()

    ckpt_path = args.ckpt_path
    if os.path.isdir(ckpt_path) and os.path.exists(os.path.join(ckpt_path, "model.ckpt")):
        ckpt_path = os.path.join(ckpt_path, "model.ckpt")

    pipeline = load_pipeline(ckpt_path, args.model_id, args.text_encoder_path)
    demo = build_demo(pipeline)
    demo.launch(share=True, server_name="0.0.0.0", server_port=args.server_port)
