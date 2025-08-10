import os
import torch
import logging
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from diffusers import StableDiffusionPipeline

# ✅ Initialize Flask App
app = Flask(__name__, static_folder="static", static_url_path="/static")
CORS(app)  # Enable CORS for frontend integration

# ✅ Set up logging
logging.basicConfig(level=logging.INFO)

# ✅ Detect GPU availability
device = "cuda" if torch.cuda.is_available() else "cpu"
logging.info(f"🚀 CUDA Available: {torch.cuda.is_available()}")
logging.info(f"🔥 Using Device: {device.upper()}")

# ✅ Load GPT-2 tokenizer and model
try:
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token  # Use EOS token as padding
    text_model = GPT2LMHeadModel.from_pretrained("gpt2").to(device)
    text_model.eval()  # Set to eval mode for inference optimization
    logging.info("✅ GPT-2 model loaded successfully!")
except Exception as e:
    logging.error(f"❌ Error loading GPT-2: {e}")

# ✅ Load Stable Diffusion model with optimization
pipe = None
try:
    pipe = StableDiffusionPipeline.from_pretrained(
        "CompVis/stable-diffusion-v1-4",
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        use_safetensors=False,
        safety_checker=None  # Disable safety checker for faster inference
    ).to(device)
    pipe.enable_attention_slicing()  # Optimize memory usage
    logging.info("✅ Stable Diffusion model loaded successfully!")
except Exception as e:
    logging.error(f"❌ Error loading Stable Diffusion: {e}")
    logging.error("⚠️ Image generation will be disabled. Please check your model files and dependencies.")

# ✅ Ensure 'static' folder exists for saving images
os.makedirs("static", exist_ok=True)

@app.route("/")
def home():
    """Simple welcome message to check if API is running."""
    return jsonify({"message": "API is running! Use /generate_story or /generate_image"})

@app.route("/generate_story", methods=["POST"])
def generate_story():
    """Generates a short story based on user prompt."""
    try:
        data = request.json
        if not data or "prompt" not in data:
            return jsonify({"error": "Missing 'prompt' in request"}), 400

        user_prompt = data["prompt"]
        logging.info(f"📝 Generating story for prompt: {user_prompt}")

        # ✅ Tokenize input and move to GPU
        inputs = tokenizer(user_prompt, return_tensors="pt", padding=True, truncation=True)
        input_ids = inputs["input_ids"].to(device)
        attention_mask = inputs["attention_mask"].to(device)

        # ✅ Generate story (inference without gradient tracking)
        with torch.no_grad():
            outputs = text_model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_length=150,  # Shortened max_length for faster output
                num_return_sequences=1,
                no_repeat_ngram_size=3,
                temperature=0.7,  # Lower temp for more coherent output
                top_k=40,
                top_p=0.85,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id
            )

        story = tokenizer.decode(outputs[0], skip_special_tokens=True)
        logging.info("✅ Story generated successfully!")
        return jsonify({"story": story})

    except Exception as e:
        logging.error(f"❌ Error generating story: {e}")
        return jsonify({"error": str(e)}), 500

@app.route("/generate_image", methods=["POST"])
def generate_image():
    """Generates an image based on user prompt."""
    try:
        if pipe is None:
            return jsonify({
                "error": "Image generation is currently unavailable. The Stable Diffusion model failed to load. Please check the server logs for details."
            }), 503

        data = request.json
        if not data or "prompt" not in data:
            return jsonify({"error": "Missing 'prompt' in request"}), 400

        prompt = data["prompt"]
        logging.info(f"🖼️ Generating image for prompt: {prompt}")

        # ✅ Generate image with optimized settings
        with torch.no_grad():
            image = pipe(prompt, guidance_scale=5.0, num_inference_steps=10).images[0]

        # ✅ Save image
        image_path = os.path.join("static", "comic_panel.png")
        image.save(image_path)

        logging.info(f"✅ Image saved at {image_path}")
        return jsonify({
            "image_url": f"http://127.0.0.1:5000/static/comic_panel.png",
            "message": "Image generated successfully!"
        })

    except Exception as e:
        logging.error(f"❌ Error generating image: {e}")
        return jsonify({"error": str(e)}), 500

@app.route("/static/<path:filename>")
def serve_image(filename):
    """Serves images from the 'static' folder."""
    return send_from_directory("static", filename)

if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)  # Use 127.0.0.1