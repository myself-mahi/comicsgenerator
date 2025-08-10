import os
from diffusers import StableDiffusionPipeline
import torch

def download_models():
    print("Downloading Stable Diffusion model files...")
    try:
        # Create cache directory if it doesn't exist
        cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")
        os.makedirs(cache_dir, exist_ok=True)
        
        # Download the model with more specific parameters
        model = StableDiffusionPipeline.from_pretrained(
            "CompVis/stable-diffusion-v1-4",  # Using a more stable model version
            torch_dtype=torch.float32,
            use_safetensors=False,  # Disabling safetensors to use regular PyTorch weights
            cache_dir=cache_dir,
            local_files_only=False,  # Force download
            resume_download=True  # Allow resuming interrupted downloads
        )
        print("✅ Model files downloaded successfully!")
        print(f"Model files are stored in: {cache_dir}")
    except Exception as e:
        print(f"❌ Error downloading model files: {e}")
        print("Please check your internet connection and try again.")
        print("If the issue persists, you may need to:")
        print("1. Check your internet connection")
        print("2. Ensure you have enough disk space")
        print("3. Try running the script again later")
        print("4. Consider downloading the model manually from Hugging Face")

if __name__ == "__main__":
    download_models() 