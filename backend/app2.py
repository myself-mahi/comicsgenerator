from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
from transformers import pipeline, set_seed
from diffusers import StableDiffusionPipeline

app = Flask(__name__)
CORS(app)  # Allow cross-origin requests

# ✅ Ensure CUDA is available
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🔥 Using Device: {device}")

# ✅ Load GPT-2 for story generation
story_generator = pipeline("text-generation", model="gpt2", device=0 if device == "cuda" else -1)
set_seed(42)
print("✅ GPT-2 model loaded successfully!")

# ✅ Load Stable Diffusion for image generation
#image_generator = StableDiffusionPipeline.from_pretrained("CompVis/stable-diffusion-v1-4").to(device)


image_generator = StableDiffusionPipeline.from_pretrained("CompVis/stable-diffusion-v1-4",torch_dtype=torch.float16).to(device)
print("✅ Stable Diffusion model loaded successfully!")

# ✅ API Route for Story Generation
@app.route('/generate_story', methods=['POST'])
def generate_story():
    try:
        data = request.get_json()
        prompt = data.get("prompt", "")

        if not prompt:
            return jsonify({"error": "No prompt provided"}), 400

        result = story_generator(prompt, max_length=200, num_return_sequences=1)
        story_text = result[0]["generated_text"]

        return jsonify({"story": story_text})

    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ✅ API Route for Image Generation
@app.route('/generate_image', methods=['POST'])
def generate_image():
    try:
        data = request.get_json()
        prompt = data.get("prompt", "")

        if not prompt:
            return jsonify({"error": "No prompt provided"}), 400

        image = image_generator(prompt).images[0]
        image_path = "generated_image.png"
        image.save(image_path)

        return jsonify({"image_url": f"http://127.0.0.1:5000/{image_path}"})

    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ✅ Run the Flask App
if __name__ == '__main__':
    app.run(host="0.0.0.0", port=5000, debug=True)
