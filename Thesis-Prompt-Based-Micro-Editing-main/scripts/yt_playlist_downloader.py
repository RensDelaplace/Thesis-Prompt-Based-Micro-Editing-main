import os
import re
import yt_dlp


def download_playlist(playlist_id, output_folder):
    """Downloads an entire YouTube playlist using yt-dlp with MP4 format."""
    
    # Construct full playlist URL
    playlist_url = f"https://www.youtube.com/playlist?list={playlist_id}"
    
    # Ensure output directory exists
    os.makedirs(output_folder, exist_ok=True)

    # yt-dlp options
    ydl_opts = {
        'outtmpl': os.path.join(output_folder, '%(playlist_title)s/%(title)s.%(ext)s'),
        'format': 'bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]',  # Force MP4 format
        'merge_output_format': 'mp4',  # Ensure merged file is MP4
        'noplaylist': False,  # Ensure full playlist download
        'ignoreerrors': True,  # Skip failed downloads
        'continuedl': True,  # Resume downloads
        'postprocessors': [{  # Merge video & audio
            'key': 'FFmpegVideoConvertor',
            'preferedformat': 'mp4',
        }],
    }

    # Start downloading
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([playlist_url])

    print("\n✅ Download Complete!")

# --- EXTRA ---

def rename_files(folder_path):
    for filename in os.listdir(folder_path):
        try:
            match = re.search(r'(CS\d+\w?).*?(?:Lecture|Lec\.?|lec\.?|lec)\s*(\d+)', filename, re.IGNORECASE)
            if match:
                course_code = match.group(1)
                lecture_number = match.group(2)
                new_filename = f"{course_code}_lec{lecture_number}.mp4"
                old_file = os.path.join(folder_path, filename)
                new_file = os.path.join(folder_path, new_filename)
                
                os.rename(old_file, new_file)
                print(f"Renamed: {filename} -> {new_filename}")
        except Exception as e:
            error_message = f"Error renaming {filename}: {e}"
            print(error_message.encode('utf-8', errors='replace').decode('utf-8'))
