import vlc
import time
import threading
import subprocess
import os
import tkinter as tk
from tkinter import ttk
from pathlib import Path


def play_video(video_path, subtitle_path=None):
    """
    Play an MP4 video with optional subtitles using VLC media player embedded in a Tkinter window.
    Allows stopping the video via a button.

    Args:
        video_path (str): Path to the video file.
        subtitle_path (str, optional): Path to the subtitle file (.srt). Default is None.
    """
    if not Path(video_path).exists():
        raise FileNotFoundError(f"Error: Video file not found at {video_path}")
    
    if subtitle_path and not Path(subtitle_path).exists():
        raise FileNotFoundError(f"Error: Subtitle file not found at {subtitle_path}")

    # Create a Tkinter window
    root = tk.Tk()
    root.title("VLC Video Player")
    root.geometry("800x600")

    # Create a frame to hold the VLC player
    video_frame = ttk.Frame(root)
    video_frame.pack(fill=tk.BOTH, expand=True)

    # Force update to get a valid window ID
    root.update_idletasks()
    root.update()

    # Initialize VLC instance and player
    instance = vlc.Instance()
    player = instance.media_player_new()

    # Set the video output to the Tkinter window
    window_id = video_frame.winfo_id()

    if os.name == "nt":  # Windows
        player.set_hwnd(window_id)
    else:  # Linux / MacOS
        player.set_xwindow(window_id)

    # Load the media file
    media = instance.media_new(str(video_path))

    # Add subtitles if provided
    if subtitle_path:
        media.add_option(f"sub-file={subtitle_path}")

    player.set_media(media)

    # Play the video after a slight delay
    def play():
        time.sleep(1)  # Small delay to ensure the player is ready
        player.play()

    threading.Thread(target=play, daemon=True).start()

    # Function to stop the video properly
    def stop_video():
        print("Stopping video...")
        player.stop()
        root.quit()  # Ensure Tkinter properly exits
        root.destroy()

    # Add a stop button for user convenience
    stop_button = ttk.Button(root, text="Stop Video", command=stop_video)
    stop_button.pack(pady=10)

    # Start the Tkinter main loop
    root.mainloop()

def extract_audio_ffmpeg(video_path, output_audio_path):
    """
    Extracts audio from a video file using FFMPEG and saves it as WAV.
    
    Returns:
        str: The path to the extracted audio file, or None if an error occurs.
    """
    if not os.path.exists(video_path):
        print(f"Error: Video file not found at {video_path}")
        return None

    try:
        command = [
            "ffmpeg", "-i", video_path, "-acodec", "pcm_s16le", "-ar", "16000", output_audio_path, "-y"
        ]
        subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        return output_audio_path
    except subprocess.CalledProcessError as e:
        print(f"Error extracting audio: {e}")
        return None

def cut_video_ffmpeg(video_path, start_time, end_time, output_video_path):
    """
    Cuts a portion of a video using FFMPEG based on start and end timestamps.
    
    Args:
        video_path (str): Path to the input video file.
        start_time (str): Start timestamp in "HH:MM:SS" or "SS" format.
        end_time (str): End timestamp in "HH:MM:SS" or "SS" format.
        output_video_path (str): Path to save the trimmed video.
    """
    if not os.path.exists(video_path):
        print(f"Error: Video file not found at {video_path}")
        return

    try:
        # Re-encode the video to ensure exact cutting
        command = [
            "ffmpeg", "-i", video_path, "-ss", start_time, "-to", end_time,
            "-c:v", "libx264", "-c:a", "aac", "-strict", "experimental", "-y", output_video_path
        ]
        subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        print(f"Video trimmed and saved to: {output_video_path}")
    except subprocess.CalledProcessError as e:
        print(f"Error trimming video: {e}")

