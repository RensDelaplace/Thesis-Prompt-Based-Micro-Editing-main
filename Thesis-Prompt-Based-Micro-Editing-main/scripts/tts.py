from pathlib import Path
import docker
import pyttsx3
import shutil
import requests
import subprocess
import time



def microsoft_tts(segments: list, clips_dir: Path, edited_dir: Path, model_cache_dir: Path):
    """Microsoft TTS with parameterized paths"""
    model_output_dir = edited_dir
    model_output_dir.mkdir(parents=True, exist_ok=True)
    
    engine = pyttsx3.init()
    
    for voice in engine.getProperty('voices'):
        if 'male' in voice.name.lower():
            engine.setProperty('voice', voice.id)
            break
    
    engine.setProperty('rate', 150)
    
    for i, segment in enumerate(segments):
        start_time = time.time()  # Start time for this segment
        output_file = model_output_dir / f"edited_{i+1}.wav"
        engine.save_to_file(segment['adjusted_text'], str(output_file))
        engine.runAndWait()
        end_time = time.time()  # End time for this segment
        
        elapsed_time = end_time - start_time
        print(f"Segment {i+1} took {elapsed_time:.2f} seconds to process.")


def f5_tts_gpu(segments: list, clips_dir: Path, edited_dir: Path, model_cache_dir: Path):
    """F5-TTS implementation using GPU-enabled Docker container"""
    client = docker.from_env()
    
    # Create model-specific output directory
    model_output_dir = edited_dir
    model_output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create directories with proper permissions
    model_cache_dir.mkdir(parents=True, exist_ok=True)
    
    # Convert Path objects to strings for Docker (Windows-compatible)
    clips_dir_str = str(clips_dir.resolve()).replace("\\", "/")
    model_cache_str = str(model_cache_dir.resolve()).replace("\\", "/")
    model_output_str = str(model_output_dir.resolve()).replace("\\", "/")

    # Start persistent container with GPU support
    container = client.containers.run(
        "redlapla/f5-tts-gpu",
        "/bin/bash",
        detach=True,
        tty=True,
        device_requests=[
            docker.types.DeviceRequest(
                driver="nvidia",
                count=-1,  # Use all available GPUs
                capabilities=[['gpu']]
            )
        ],
        volumes={
            clips_dir_str: {'bind': '/workspace/F5-TTS/input', 'mode': 'ro'},
            model_cache_str: {'bind': '/root/.cache/huggingface/hub', 'mode': 'rw'},
            model_output_str: {'bind': '/workspace/F5-TTS/tests', 'mode': 'rw'}
        },
        auto_remove=False
    )

    try:
        for i, segment in enumerate(segments):
            # File discovery with 1-based indexing
            audio_file_name = f"clip_{i+1}.wav"
            if not (clips_dir / audio_file_name).exists():
                audio_file_name = f"clip_{i+1}.mp3"

            # Build the command
            command = (
                f'python src/f5_tts/infer/infer_cli.py '
                f'--model F5TTS_v1_Base '
                f'--ref_audio /workspace/F5-TTS/input/{audio_file_name} '
                f'--ref_text "{segment["original_text"]}" '
                f'--gen_text "{segment["adjusted_text"]}" '
                f'--output_file "{audio_file_name}"'
            )

            start_time = time.time()
            exit_code, output = container.exec_run(command)
            end_time = time.time()
            duration = end_time - start_time

            if exit_code == 0:
                print(f"Processed segment {i+1} successfully in {duration:.2f} seconds")
                # Move file from container's tests directory to model output dir
                target_path = model_output_dir / f"edited_{i+1}.wav"
                if target_path.exists():
                    target_path.unlink()  # Delete if exists
                shutil.move(str(model_output_dir / audio_file_name), str(target_path))
            else:
                print(f"Error processing segment {i+1} (took {duration:.2f} seconds): {output.decode()}")
                
    finally:
        container.stop()
        container.remove()

def coqui_tts(segments: list, clips_dir: Path, edited_dir: Path, model_cache_dir: Path, language: str = "en"):
    """Coqui TTS with parameterized paths and language"""
    # Validate language parameter
    valid_languages = ["en", "es", "fr", "de", "it", "pt", "pl", "tr", "ru", "nl", "cs", "ar", "zh-cn", "ja", "hu", "ko", "hi"]
    if language not in valid_languages:
        raise ValueError(f"Invalid language code. Must be one of: {', '.join(valid_languages)}")

    # Create model-specific output directory
    model_output_dir = edited_dir
    model_output_dir.mkdir(parents=True, exist_ok=True)

    # Convert paths to absolute paths and replace backslashes with forward slashes
    clips_dir_abs = clips_dir.resolve().as_posix()  # Use forward slashes
    model_output_dir_abs = model_output_dir.resolve().as_posix() 
    model_cache_dir_abs = model_cache_dir.resolve().as_posix()
    
    # Initialize Docker client
    client = docker.from_env()

    for i, segment in enumerate(segments):
        audio_file_name = f"clip_{i+1}.wav"
        if not (clips_dir / audio_file_name).exists():
            audio_file_name = f"clip_{i+1}.mp3"
        
        # Run the Coqui TTS container
        container = client.containers.run(
            "ghcr.io/coqui-ai/tts:latest",
            detach=True,
            remove=True,
            runtime="nvidia",
            volumes={
                clips_dir_abs: {"bind": "/clips", "mode": "ro"},
                model_output_dir_abs: {"bind": "/output", "mode": "rw"},
                model_cache_dir_abs: {"bind": "/root/.local/share/tts", "mode": "rw"}
            },
            environment={
                "COQUI_TOS_AGREED": "1",
                "XDG_DATA_HOME": "/root/.local/share"
            },
            command=[
                "--text", segment['adjusted_text'],
                "--speaker_wav", f"/clips/{audio_file_name}",
                "--model_name", "tts_models/multilingual/multi-dataset/xtts_v2",
                "--language_idx", language,
                "--use_cuda", "true",
                "--out_path", f"/output/edited_{i+1}.wav"
            ]
        )

        # Stream container logs
        for line in container.logs(stream=True):
            print(line.decode())

        segment['tts_file'] = model_output_dir / f"edited_{i+1}.wav"
        
def fish_speech(segments: list, clips_dir: Path, edited_dir: Path, model_cache_dir: Path):
    """Fish Speech with GPU support and persistent compilation cache"""
    from docker.errors import DockerException
    
    # Setup directories
    model_output_dir = edited_dir
    model_output_dir.mkdir(parents=True, exist_ok=True)
    fish_speech_checkpoint = model_cache_dir / "fish-speech-1.5"

    # Download model if missing
    if not fish_speech_checkpoint.exists():
        print("⏳ Downloading model checkpoints...")
        subprocess.run([
            "huggingface-cli", "download", "fishaudio/fish-speech-1.5",
            "--local-dir", str(fish_speech_checkpoint), "--quiet"
        ], check=True)

    # Docker configuration
    client = docker.from_env()
    server = None
    
    try:
        server = client.containers.run(
            "fishaudio/fish-speech:latest-dev",
            command=(
                "python -m tools.api_server --listen 0.0.0.0:8080 "
                "--llama-checkpoint-path /checkpoints/fish-speech-1.5 "
                "--decoder-checkpoint-path /checkpoints/fish-speech-1.5/firefly-gan-vq-fsq-8x1024-21hz-generator.pth "
                "--decoder-config-name firefly_gan_vq "
                "--compile"
            ),
            detach=True,
            device_requests=[docker.types.DeviceRequest(count=-1, capabilities=[['gpu']])],
            environment={"TORCH_HOME": "/cache"},
            ports={'8080': 8080},
            volumes={
                str(clips_dir.absolute()): {"bind": "/clips", "mode": "ro"},
                str(model_output_dir.absolute()): {"bind": "/output", "mode": "rw"},
                str(fish_speech_checkpoint.absolute()): {"bind": "/checkpoints/fish-speech-1.5", "mode": "ro"},
                str(model_cache_dir.absolute()): {"bind": "/cache", "mode": "rw"},
            }
        )

        # Wait for server readiness
        for _ in range(30):
            try:
                if requests.get("http://localhost:8080", timeout=5).ok:
                    break
                time.sleep(20)
            except (requests.ConnectionError, requests.Timeout):
                time.sleep(20)
        else:
            raise TimeoutError("Server failed to start")

        # Process segments using Docker SDK
        for i, segment in enumerate(segments):
            start_time = time.time()  # Start time for this segment
            output_file = model_output_dir / f"edited_{i+1}.wav"
            audio_file_name = f"clip_{i+1}.wav"
            
            result = server.exec_run([
                "python", "-m", "tools.api_client",
                "--text", segment['adjusted_text'],
                "--reference_audio", f"/clips/{audio_file_name}",
                "--reference_text", segment['original_text'],
                "--output", f"/output/edited_{i+1}",
                "--format", "wav",
                "--no-play"
            ])
            end_time = time.time()  # End time for this segment
            elapsed_time = end_time - start_time
            
            if result.exit_code == 0 and output_file.exists():
                print(f"✅ Segment {i+1}: Generated {output_file.name} in {elapsed_time:.2f} seconds.")
            else:
                print(f"❌ Segment {i+1}: Failed to generate {output_file.name} in {elapsed_time:.2f} seconds.")
                print(result.output.decode())

    finally:
        # Cleanup container
        if server:
            print("🛑 Stopping and removing container...")
            try:
                server.stop(timeout=10)
            except DockerException:
                pass
            server.remove()
