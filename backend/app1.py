import torch
import logging
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from transformers import GPT2Tokenizer, GPT2LMHeadModel
from diffusers import StableDiffusionPipeline
import os

# Logging setup
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)  # Enable CORS for frontend

# Ensure static folder exists
os.makedirs("static", exist_ok=True)

# Check for CUDA availability
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger.info(f"🔥 Using Device: {device}")

# Load GPT-2 for text generation
try:
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token  # Fix padding issue
    model = GPT2LMHeadModel.from_pretrained("gpt2").to(device)
    logger.info("✅ GPT-2 model loaded successfully!")
except Exception as e:
    logger.error(f"❌ Error loading GPT-2 model: {e}")

# Load Stable Diffusion for image generation
try:
    sd_pipeline = StableDiffusionPipeline.from_pretrained(
        "stabilityai/stable-diffusion-2-1",
        torch_dtype=torch.float16
    ).to(device)
    logger.info("✅ Stable Diffusion model loaded successfully!")
except Exception as e:
    logger.error(f"❌ Error loading Stable Diffusion model: {e}")

@app.route("/")
def home():
    return jsonify({"message": "AI Comic Generator API is running!"}), 200

@app.route("/generate_story", methods=["POST"])
def generate_story():
    try:
        data = request.json
        prompt = data.get("prompt", "").strip()

        if not prompt:
            return jsonify({"error": "Prompt is required!"}), 400

        inputs = tokenizer(prompt, return_tensors="pt", padding=True, truncation=True).to(device)
        output = model.generate(
            **inputs, 
            max_length=200, 
            num_return_sequences=1, 
            temperature=0.8, 
            top_k=50, 
            top_p=0.9,
            no_repeat_ngram_size=3,  # Avoid repetitive phrases
            do_sample=True
        )
        story = tokenizer.decode(output[0], skip_special_tokens=True)

        # Remove excessive repetitions
        unique_sentences = list(dict.fromkeys(story.split(". ")))
        clean_story = ". ".join(unique_sentences)

        return jsonify({"story": clean_story}), 200
    except Exception as e:
        logger.error(f"❌ Error generating story: {e}")
        return jsonify({"error": "Failed to generate story!"}), 500

@app.route("/generate_comic", methods=["POST"])
def generate_comic():
    try:
        data = request.json
        prompt = data.get("prompt", "").strip()

        if not prompt:
            return jsonify({"error": "Prompt is required!"}), 400

        image = sd_pipeline(prompt, guidance_scale=7.5).images[0]
        image_path = "static/comic.png"
        image.save(image_path)

        return jsonify({"image_url": f"/static/comic.png"}), 200
    except Exception as e:
        logger.error(f"❌ Error generating comic image: {e}")
        return jsonify({"error": "Failed to generate comic image!"}), 500

@app.route('/static/<filename>')
def serve_static(filename):
    return send_from_directory("static", filename)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
