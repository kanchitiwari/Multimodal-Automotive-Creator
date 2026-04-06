from flask import Flask, request, jsonify, send_from_directory
import requests
import torch
from diffusers import StableDiffusionPipeline
import os
import threading

app = Flask(__name__)

# -------- Load Stable Diffusion --------
pipe = StableDiffusionPipeline.from_pretrained(
    "stabilityai/sd-turbo",
    torch_dtype=torch.float32
)
pipe = pipe.to("cpu")
pipe.enable_attention_slicing()

# -------- Ollama URL --------
OLLAMA_URL = "http://localhost:11434/api/generate"

# Ensure output folder exists
os.makedirs("outputs", exist_ok=True)


# -------- Serve images --------
@app.route('/outputs/<filename>')
def get_image(filename):
    return send_from_directory('outputs', filename)


# -------- Background image generation --------
def generate_image(prompt, filename):
    try:
        image = pipe(
            prompt,
            num_inference_steps=4,
            height=192,
            width=192
        ).images[0]

        image.save(f"outputs/{filename}", format="JPEG", quality=50)
        print("Image saved:", filename)

    except Exception as e:
        print("IMAGE ERROR:", e)


# -------- MAIN ROUTE --------
@app.route('/generate', methods=['POST'])
def generate():
    data = request.json
    prompt = data['prompt']

    # -------- Step 1: LLM --------
    try:
        llm_res = requests.post(
            OLLAMA_URL,
            json={
                "model": "tinyllama",
                "prompt": f"Describe this car design professionally: {prompt}",
                "stream": False
            }
        )

        llm_data = llm_res.json()
        description = llm_data.get("response", "No description")

    except Exception as e:
        print("LLM ERROR:", e)
        description = "LLM not working"

    # -------- Step 2: Start image generation in background --------
    filename = "output.jpg"

    thread = threading.Thread(target=generate_image, args=(prompt, filename))
    thread.start()

    # -------- RETURN IMMEDIATELY --------
    return jsonify({
        "text": description,
        "image_path": f"outputs/{filename}"
    })


if __name__ == '__main__':
    app.run(host="0.0.0.0", port=5000, debug=False)