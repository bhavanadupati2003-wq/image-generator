import torch
import gradio as gr
from diffusers import DiffusionPipeline
from datetime import datetime
import os

# -----------------------------
# Device
# -----------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"

# -----------------------------
# Load model (once)
# -----------------------------
pipe = DiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    safety_checker=None
)
pipe.to(device)

# -----------------------------
# Output folder
# -----------------------------
os.makedirs("generated_images", exist_ok=True)

# -----------------------------
# Generate function
# -----------------------------
def generate_image(prompt, negative_prompt, steps, guidance):
    image = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        num_inference_steps=steps,
        guidance_scale=guidance,
        width=512,
        height=512
    ).images[0]

    path = f"generated_images/img_{datetime.now().strftime('%H%M%S')}.png"
    image.save(path)

    return image, path

# -----------------------------
# UI
# -----------------------------
with gr.Blocks() as app:
    gr.Markdown(
        """
        # 🎨 AI Image Generator
        Create stunning images from text — fast & mobile friendly
        """
    )

    with gr.Row(equal_height=True):

        # -------- LEFT SIDE (Controls)
        with gr.Column(scale=1):
            prompt = gr.Textbox(
                label="✨ Prompt",
                placeholder="A dog is sleeping on grass, ultra realistic",
                lines=3
            )

            negative_prompt = gr.Textbox(
                label="🚫 Negative Prompt",
                value="blurry, low quality, distorted face",
                lines=2
            )

            steps = gr.Slider(
                minimum=10,
                maximum=30,
                value=15,
                step=1,
                label="🧠 Steps"
            )

            guidance = gr.Slider(
                minimum=5.0,
                maximum=10.0,
                value=7.0,
                step=0.5,
                label="🎯 Guidance"
            )

            generate_btn = gr.Button(
                "🚀 Generate Image",
                variant="primary"
            )

        # -------- RIGHT SIDE (Result)
        with gr.Column(scale=1):
            output_image = gr.Image(
                label="🖼️ Generated Image",
                height=520
            )
            download = gr.File(
                label="⬇️ Download Image"
            )

    generate_btn.click(
        fn=generate_image,
        inputs=[prompt, negative_prompt, steps, guidance],
        outputs=[output_image, download]
    )

app.launch()
