import os
from huggingface_hub import snapshot_download
import subprocess

# === CONFIGURABLE ===
MODEL_ID = "redlapla/lecturedit-checkpoints"  # Example model
DOWNLOAD_DIR = "./model_cache"
DOCKER_IMAGES = [
    "ghcr.io/jim60105/whisperx:base-en",
    "redlapla/f5-tts-gpu:latest",
    "fishaudio/fish-speech:latest-dev",
    "ghcr.io/coqui-ai/tts:latest",
    "redlapla/wav2lip:latest"
]

# === CREATE DIR IF NEEDED ===
os.makedirs(DOWNLOAD_DIR, exist_ok=True)

# === DOWNLOAD FROM HUGGING FACE ===
print(f"Downloading model '{MODEL_ID}' to '{DOWNLOAD_DIR}'...")
snapshot_download(
    repo_id=MODEL_ID,
    local_dir=DOWNLOAD_DIR,
    resume_download=True
    # allow_patterns=["*.pt", "*.bin"],  # Download only .pt or .bin files
    # ignore_patterns=["*.txt", "*.md"],  # Optionally ignore specific file types
)
print("✅ Model download complete.")

# === PULL DOCKER IMAGES ===
for image in DOCKER_IMAGES:
    print(f"Pulling Docker image: {image}...")
    subprocess.run(["docker", "pull", image], check=True)
    print(f"✅ Pulled {image}")

print("\n🎉 All done!")
