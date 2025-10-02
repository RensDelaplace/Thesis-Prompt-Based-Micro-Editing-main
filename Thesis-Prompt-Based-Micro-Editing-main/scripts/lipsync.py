import docker
import os
from pathlib import Path

def run_wav2lip(
    input_video,
    input_audio,
    input_path="./inputs",
    output_path="./outputs", 
    model_cache_path="./model_cache",
    checkpoint_file="wav2lip.pth",
    docker_image="redlapla/wav2lip",
    auto_pull=True
):
    """
    Run Wav2Lip lip-syncing using Docker
    
    Parameters:
    -----------
    input_path : str
        Directory containing input files
    output_path : str
        Directory where results will be saved
    model_cache_path : str
        Base directory for model files and checkpoints
    input_video : str
        Filename of input video in input_path
    input_audio : str
        Filename of input audio in input_path
    checkpoint_file : str
        Filename of model checkpoint in checkpoints_path
    docker_image : str
        Name of the Docker image to use
    auto_pull : bool
        Whether to automatically pull the image if not found locally
    """
    
    # Initialize Docker client
    client = docker.from_env()
    
    # Define checkpoints path as a subfolder of model_cache
    checkpoints_path = os.path.join(model_cache_path, "wav2lip")
    
    # Convert to absolute paths
    current_dir = os.getcwd()
    abs_input_path = os.path.abspath(os.path.join(current_dir, input_path))
    abs_output_path = os.path.abspath(os.path.join(current_dir, output_path))
    abs_model_cache_path = os.path.abspath(os.path.join(current_dir, model_cache_path))
    abs_checkpoints_path = os.path.abspath(os.path.join(current_dir, checkpoints_path))
    
    # Ensure directories exist
    for directory in [abs_input_path, abs_output_path, abs_model_cache_path, abs_checkpoints_path]:
        Path(directory).mkdir(exist_ok=True, parents=True)
    
    # Define volumes to mount
    volumes = {
        abs_input_path: {'bind': '/app/inputs', 'mode': 'rw'},
        abs_output_path: {'bind': '/app/results', 'mode': 'rw'},
        abs_checkpoints_path: {'bind': '/app/checkpoints', 'mode': 'rw'},
        abs_model_cache_path: {'bind': '/app/cache', 'mode': 'rw'}
    }
    
    # Command to run inside the container
    command = f"python3 inference.py --checkpoint ./checkpoints/{checkpoint_file} --face ./inputs/{input_video} --audio ./inputs/{input_audio}"
    
    print("Starting Wav2Lip processing...")
    print(f"Using input video: {input_path}/{input_video}")
    print(f"Using input audio: {input_path}/{input_audio}")
    print(f"Using checkpoint: {checkpoints_path}/{checkpoint_file}")
    print(f"Results will be saved to: {output_path}")
    
    try:
        # Check if image exists locally
        try:
            client.images.get(docker_image)
            print(f"Using local image: {docker_image}")
        except docker.errors.ImageNotFound:
            if auto_pull:
                print(f"Image {docker_image} not found locally. Pulling from Docker Hub...")
                try:
                    client.images.pull(docker_image)
                    print(f"Successfully pulled {docker_image}")
                except Exception as e:
                    print(f"Failed to pull image: {e}")
                    return False
            else:
                print(f"Error: Image '{docker_image}' not found locally and auto_pull is disabled.")
                return False
        
        # Run the container
        container = client.containers.run(
            image=docker_image,
            command=command,
            volumes=volumes,
            device_requests=[docker.types.DeviceRequest(count=-1, capabilities=[['gpu']])],
            remove=True,  # Equivalent to --rm
            detach=True   # Run in background
        )
        
        # Stream logs
        for line in container.logs(stream=True, follow=True):
            print(line.decode('utf-8').strip())
        
        print("Processing complete. Check the outputs directory for results.")
        return True
        
    except docker.errors.ContainerError as e:
        print(f"Container error: {e}")
    except docker.errors.APIError as e:
        print(f"Docker API error: {e}")
    except Exception as e:
        print(f"Unexpected error: {e}")
        
    return False