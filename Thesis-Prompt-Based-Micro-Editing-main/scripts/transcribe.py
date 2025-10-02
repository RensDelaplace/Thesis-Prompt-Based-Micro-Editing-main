import subprocess
from pathlib import Path

# Run the docker container which does the transcription
def run_whisperx(audio_names, input_dir: Path, output_dir: Path, model_cache_dir: Path, model="base.en", output_format="srt", tag="base-en", align_model="WAV2VEC2_ASR_BASE_960H", batch_size=1):
    """
    Runs WhisperX inside a Docker container with proper model caching and argument handling.
    """
    # Convert relative paths to absolute paths
    input_dir = input_dir.resolve()
    output_dir = output_dir.resolve()
    model_cache_dir = model_cache_dir.resolve()
    
    # Ensure directories exist
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_cache_dir.mkdir(parents=True, exist_ok=True)
    
    image_name = f"ghcr.io/jim60105/whisperx:{tag}"
    
    # Container paths
    container_path = Path("/app")
    cache_path = Path("/root/.cache")
    
    # Audio file paths in container
    audio_files = [str(container_path / "intermediate/audio" / audio_name) for audio_name in audio_names]
    
    # Construct the Docker command
    docker_cmd = [
        "docker", "run", "--rm", "--gpus", "all",
        "--runtime=nvidia",
        "-v", f"{input_dir}:/app/audio",
        "-v", f"{output_dir}:/app/transcripts",
        "-v", f"{model_cache_dir}:/root/.cache",
        "-e", "HF_HOME=/root/.cache/huggingface",
        image_name,
        "--",
        f"/app/audio/{audio_names[0]}",
        "--output_format", output_format,
        "--output_dir", "/app/transcripts",
        "--model", str(model),
        #"--align_model", str(align_model),
        "--batch_size", str(batch_size),
        "--max_line_width", "50",
        "--max_line_count", "2",
        "--highlight_words", "True",
        "--language", "en",
        "--task", "transcribe",
        "--print_progress", "True"
    ]


    try:
        # Run the command
        result = subprocess.run(
            docker_cmd,
            check=True,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE
        )
        print(result.stdout)
    except subprocess.CalledProcessError as e:
        print(f"Error occurred: {e}")
        print(f"Error output:\n{e.stderr}")
        if "docker: not found" in e.stderr:
            print("Docker might not be installed or not in PATH")
        elif "Cannot connect" in e.stderr:
            print("Docker daemon might not be running")
    except Exception as e:
        print(f"Unexpected error: {e}")