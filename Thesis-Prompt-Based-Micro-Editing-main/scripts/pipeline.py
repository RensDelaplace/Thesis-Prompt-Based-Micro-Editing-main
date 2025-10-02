import os
import re
import shutil
from pathlib import Path
import time
import torch
import torchaudio
from speechbrain.inference import SpectralMaskEnhancement
import inflect
import subprocess
import video_utils
from transcribe import run_whisperx
from edit_transcript import *
from tts import f5_tts_gpu, microsoft_tts, coqui_tts, fish_speech
from edit_audio import paste_audio_segments, parse_time
import json
from pydub import AudioSegment
import logging
from lipsync import run_wav2lip
import numpy as np

def clear_intermediate_folder():
    folder = './intermediate'
    if not os.path.exists(folder):
        print(f"The folder '{folder}' does not exist.")
        return

    for item in os.listdir(folder):
        item_path = os.path.join(folder, item)
        try:
            if os.path.isfile(item_path) or os.path.islink(item_path):
                os.unlink(item_path)
            elif os.path.isdir(item_path):
                shutil.rmtree(item_path)
        except Exception as e:
            print(f'Failed to delete {item_path}. Reason: {e}')

def enhance_audio(input_path_abs_str: str) -> tuple[str, float]:
    """
    Enhance audio using SpeechBrain's SpectralMaskEnhancement model.
    For videos, extracts audio, enhances it, and replaces original audio.
    For audio files, enhances directly.
    Returns absolute path to enhanced file and processing time.
    """
    start_time = time.time()
    input_path = Path(input_path_abs_str)
    is_video = input_path.suffix.lower() in ['.mp4', '.mkv', '.mov', '.avi']
    cwd = Path.cwd()

    # Prepare audio file path
    audio_file = input_path.with_suffix('.wav') if is_video else input_path
    enhanced_audio = audio_file.with_stem(audio_file.stem + '_enhanced')

    if is_video:
        # Extract audio from video
        subprocess.run([
            'ffmpeg', '-i', str(input_path), '-acodec', 'pcm_s16le', '-ar', '16000',
            str(audio_file), '-y'
        ], check=True, capture_output=True, text=True)

    # Load and enhance audio
    model = SpectralMaskEnhancement.from_hparams(source='speechbrain/metricgan-plus-voicebank')
    
    # Try relative path for model, fall back to absolute
    try:
        audio_path = str(audio_file.relative_to(cwd))
    except ValueError:
        audio_path = str(audio_file)

    if not audio_file.exists():
        raise FileNotFoundError(f'Audio file not found: {audio_file}')

    # Enhance audio waveform
    noisy_waveform = model.load_audio(audio_path)
    noisy_batch = noisy_waveform.unsqueeze(0)
    enhanced_signal = model.enhance_batch(noisy_batch, lengths=torch.tensor([1.0])).squeeze(0).cpu()

    # Ensure correct tensor dimensions
    if enhanced_signal.dim() == 1:
        enhanced_signal = enhanced_signal.unsqueeze(0)

    # Save enhanced audio
    torchaudio.save(str(enhanced_audio), enhanced_signal, model.hparams.sample_rate, format='wav')

    if is_video:
        # Replace audio in video
        output_video = input_path.with_stem(input_path.stem + '_enhanced')
        subprocess.run([
            'ffmpeg', '-i', str(input_path), '-i', str(enhanced_audio),
            '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k',
            '-map', '0:v:0', '-map', '1:a:0', str(output_video), '-y'
        ], check=True, capture_output=True, text=True)

        # Clean up temporary files
        for file in [audio_file, enhanced_audio]:
            if file.exists():
                os.remove(file)

        return str(output_video), time.time() - start_time

    return str(enhanced_audio), time.time() - start_time

def transcribe_video(video_path):
    """Transcribes video audio with WhisperX and returns parsed subtitles content along with the transcription duration."""
    
    start_time = time.time()  # Record start time
    
    video_path = Path(video_path).resolve()
    audio_dir = Path("intermediate") / video_path.stem / "audio"
    transcripts_dir = audio_dir.parent / "transcripts"
    model_cache_dir = Path("model_cache")
    
    # Create directories
    audio_dir.mkdir(parents=True, exist_ok=True)
    transcripts_dir.mkdir(parents=True, exist_ok=True)
    model_cache_dir.mkdir(parents=True, exist_ok=True)
    
    # Extract audio and run WhisperX
    output_audio_path = audio_dir / f"{video_path.stem}.wav"
    extracted_audio_path = video_utils.extract_audio_ffmpeg(video_path, output_audio_path)
    run_whisperx([extracted_audio_path.name], audio_dir, transcripts_dir, model_cache_dir, model="base.en")
    
    # Generate parsed subtitles and clean transcript
    srt_path = transcripts_dir / f"{video_path.stem}.srt"
    parsed_subtitles_path = transcripts_dir / "parsed_subtitles.txt"
    clean_transcript_path = transcripts_dir / "clean_transcript.txt"
    
    subtitles = parse_srt(srt_path)
    write_parsed_subtitles(subtitles, parsed_subtitles_path)
    write_clean_transcript(subtitles, clean_transcript_path)
    
    end_time = time.time()  # Record end time
    duration = end_time - start_time  # Calculate duration
    
    return parsed_subtitles_path, duration

def preprocess_segments(segments: list) -> list:
    abbreviations = {
        "Dr.": "Doctor", "Mr.": "Mister", "Mrs.": "Missus", "Ms.": "Miss", "St.": "Saint",
        "Ave.": "Avenue", "Blvd.": "Boulevard", "Rd.": "Road", "Ln.": "Lane", "etc.": "et cetera",
        "e.g.": "for example", "i.e.": "that is", "vs.": "versus", "U.S.A.": "USA", "U.K.": "UK",
        "a.m.": "AM", "p.m.": "PM"
    }
    inflect_engine = inflect.engine()
    for segment in segments:
        text = segment['adjusted_text']
        # Convert numbers to words
        text = re.sub(r'\d+(\.\d+)?', lambda x: inflect_engine.number_to_words(x.group()), text)
        # Replace abbreviations
        for abbrev, full in abbreviations.items():
            text = text.replace(abbrev, full)
        # Normalize whitespace
        segment['adjusted_text'] = ' '.join(text.split())
    
    return segments


def adjust_bounds_to_silence(
    start: float,
    end: float,
    audio_path: str,
    search_range: float = 0.5,  # Search ±500ms around start/end
    window_size: int = 50  # Window size for volume analysis
) -> tuple[float, float]:
    sound = AudioSegment.from_wav(audio_path)
    total_ms = len(sound)
    start_ms = int(start * 1000)
    end_ms = int(end * 1000)

    # Define search windows: ±search_range around start and end
    start_search_begin = max(start_ms - int(search_range * 1000), 0)
    start_search_end = min(start_ms + int(search_range * 1000), total_ms)
    end_search_begin = max(end_ms - int(search_range * 1000), 0)
    end_search_end = min(end_ms + int(search_range * 1000), total_ms)

    def find_quietest_point(audio_slice, start_offset_ms: int, original_ms: int, window_ms=window_size):
        if len(audio_slice) <= window_ms:
            print(f"Audio slice too short: {len(audio_slice)}ms")
            return original_ms
        
        # Collect dBFS values for all windows
        volumes = []
        timestamps_ms = []
        for i in range(0, len(audio_slice) - window_ms, window_ms // 2):
            w = audio_slice[i:i + window_ms]
            vol = w.dBFS
            volumes.append(vol)
            timestamps_ms.append(start_offset_ms + i)
            print(f"Window at {(start_offset_ms + i) / 1000.0:.3f}s: {vol:.2f} dBFS")
        
        if not volumes:
            print("No valid windows found, returning original timestamp")
            return original_ms

        # Compute dynamic threshold: mean dBFS minus one standard deviation
        volumes_np = np.array(volumes)
        mean_vol = np.mean(volumes_np)
        std_vol = np.std(volumes_np)
        dynamic_threshold = mean_vol - std_vol if std_vol > 0 else mean_vol - 10.0  # Fallback if std is 0
        print(f"Dynamic threshold: {dynamic_threshold:.2f} dBFS (mean: {mean_vol:.2f}, std: {std_vol:.2f})")

        # Find first window below dynamic threshold, prioritizing proximity to original_ms
        min_dist = float('inf')
        quietest_pos = original_ms
        quietest_vol = float('inf')
        for vol, ts_ms in zip(volumes, timestamps_ms):
            dist = abs(ts_ms - original_ms)
            if vol <= dynamic_threshold:
                print(f"Quiet spot found at {ts_ms / 1000.0:.3f}s: {vol:.2f} dBFS (distance: {dist / 1000.0:.3f}s)")
                # Return first quiet spot closer to original_ms
                if dist < min_dist:
                    min_dist = dist
                    quietest_pos = ts_ms
                    quietest_vol = vol
            # Track quietest overall spot as fallback
            if vol < quietest_vol:
                quietest_vol = vol
                quietest_pos = ts_ms

        if quietest_pos != original_ms:
            print(f"Selected quiet spot at {quietest_pos / 1000.0:.3f}s: {quietest_vol:.2f} dBFS")
            return quietest_pos
        
        # Fallback: return quietest spot if no window is below threshold
        min_vol_idx = np.argmin(volumes)
        quietest_pos = timestamps_ms[min_vol_idx]
        print(f"No spot below threshold, using quietest at {quietest_pos / 1000.0:.3f}s: {volumes[min_vol_idx]:.2f} dBFS")
        return quietest_pos

    # Adjust start time
    start_slice = sound[start_search_begin:start_search_end]
    new_start_ms = find_quietest_point(start_slice, start_search_begin, start_ms)
    new_start = new_start_ms / 1000.0

    # Adjust end time
    end_slice = sound[end_search_begin:end_search_end]
    new_end_ms = find_quietest_point(end_slice, end_search_begin, end_ms)
    new_end = new_end_ms / 1000.0

    # Ensure new_end is after new_start and within bounds
    new_end = min(new_end, total_ms / 1000.0)
    if new_end <= new_start:
        print(f"Warning: new_end ({new_end:.3f}s) <= new_start ({new_start:.3f}s), reverting to original end")
        new_end = end
    if new_start >= new_end:
        print(f"Warning: new_start ({new_start:.3f}s) >= new_end ({new_end:.3f}s), reverting to original start")
        new_start = start

    return new_start, new_end

def get_media_metadata(media_path: str, duration_only: bool = False) -> tuple[int, float] | float | None:
    """Retrieve duration or (total_frames, duration) of a media file using ffprobe."""
    logger = logging.getLogger(__name__)
    try:
        cmd_duration = ['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'json', media_path]
        duration = float(json.loads(subprocess.run(cmd_duration, capture_output=True, text=True, check=True).stdout)['format']['duration'])
        if duration_only:
            return duration
        cmd_frames = ['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-count_frames', '-show_entries', 'stream=nb_read_frames', '-print_format', 'csv=p=0', media_path]
        total_frames = int(subprocess.run(cmd_frames, capture_output=True, text=True, check=True).stdout.strip())
        return total_frames, duration
    except Exception as e:
        logger.error(f"Failed to get metadata for {media_path}: {e}")
        return None if duration_only else RuntimeError(f"Error retrieving metadata: {e}")


def seconds_to_srt(seconds):
    """Convert seconds to SRT timestamp format (e.g., 3.278 -> '00:00:03,278')."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds % 1) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"

def setup_directories(video_path: Path) -> tuple[Path, Path, Path]:
    """Sets up the necessary intermediate and output directories."""
    base_dir = Path("intermediate") / video_path.stem
    output_dir = Path("output")
    model_cache_dir = Path("model_cache")
    folders = ["transcripts", "clips", "edited_clips", "audio"]
    for sub in folders:
        (base_dir / sub).mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_cache_dir.mkdir(parents=True, exist_ok=True)
    return base_dir, output_dir, model_cache_dir

def prepare_transcripts(video_path: Path, base_dir: Path) -> Path:
    """Copies and prepares the transcript for editing."""
    clean = base_dir / "transcripts" / "clean_transcript.txt"
    adjusted = base_dir / "transcripts" / "adjusted_transcript.txt"
    srt_file = base_dir / "transcripts" / f"{video_path.stem}.srt"
    if not clean.exists():
        raise FileNotFoundError(f"Missing transcript: {clean}")
    if not srt_file.exists():
        raise FileNotFoundError(f"Missing SRT file: {srt_file}")
    shutil.copyfile(clean, adjusted)
    print(f"Edit transcript: {adjusted}")
    input("Press Enter when done editing... ")
    return adjusted

def compute_edited_segments(video_path: Path, base_dir: Path, adjusted_transcript: Path) -> list:
    """Computes the edited segments based on the adjusted transcript."""
    srt_file = base_dir / "transcripts" / f"{video_path.stem}.srt"
    subs = parse_srt(srt_file)
    segments = compare_transcripts_and_get_timestamps(subs, base_dir / "transcripts" / "clean_transcript.txt", adjusted_transcript)
    if segments is None or not segments:
        raise ValueError("No segments returned from compare_transcripts_and_get_timestamps")
    return segments

def extract_original_audio(video_path: Path, base_dir: Path) -> Path:
    """Extracts the original audio from the video."""
    orig_audio = base_dir / "audio" / f"{video_path.stem}_original_audio.wav"
    if not orig_audio.exists():
        subprocess.run([
            'ffmpeg', '-y', '-i', str(video_path),
            '-vn', '-acodec', 'pcm_s16le', '-ar', '44100', '-ac', '2',
            str(orig_audio)
        ], check=True)
    return orig_audio

def get_video_metadata(video_path: Path) -> tuple[float, float]:
    """Retrieves video metadata (FPS and duration)."""
    info = json.loads(subprocess.run([
        'ffprobe', '-v', 'error', '-select_streams', 'v:0',
        '-print_format', 'json', '-show_entries', 'stream=r_frame_rate,duration',
        str(video_path)
    ], capture_output=True, text=True).stdout)
    fps = eval(info['streams'][0]['r_frame_rate'])
    duration = float(info['streams'][0]['duration'])
    print(f"Video metadata: Total frames={int(fps * duration)}, Duration={duration:.3f}s")
    print(f"Calculated FPS: {fps:.3f}")
    return fps, duration

def align_segments_to_silence(segments: list, orig_audio: Path, duration: float) -> list:
    """Adjusts segment boundaries to silent periods."""
    for idx, seg in enumerate(segments):
        print(f"Raw segment {idx}: {seg}")
        try:
            start_val = seg.get('start') or seg.get('start_time')
            end_val = seg.get('end') or seg.get('end_time')
            s = float(start_val) / 1000 if isinstance(start_val, (int, float)) or (isinstance(start_val, str) and start_val.isdigit()) else parse_time(start_val) / 1000
            e = float(end_val) / 1000 if isinstance(end_val, (int, float)) or (isinstance(end_val, str) and end_val.isdigit()) else parse_time(end_val) / 1000
        except Exception as e:
            print(f"Error parsing segment {idx} timestamps: {e}")
            raise
        if e > duration:
            e = duration
        print(f"Segment {idx}: Original timestamps - Start: {s:.3f}s, End: {e:.3f}s")
        seg['start'], seg['end'] = adjust_bounds_to_silence(s, e, str(orig_audio))
        seg['start_time'] = seconds_to_srt(seg['start'])
        seg['end_time'] = seconds_to_srt(seg['end'])
        print(f"Segment {idx}: Adjusted timestamps (quiet spots) - Start: {seg['start']:.3f}s ({seg['start_time']}), End: {seg['end']:.3f}s ({seg['end_time']})")
    return segments

def process_original_audio_clips(segments: list, orig_audio: Path, base_dir: Path, fps: float) -> list:
    """Preprocesses and slices the original audio into clips."""
    segments = preprocess_segments(segments)
    clips_dir = base_dir / "clips"
    for idx, seg in enumerate(segments):
        clip = AudioSegment.from_wav(str(orig_audio))[int(seg['start']*1000):int(seg['end']*1000)]
        clip = clip.fade_in(20).fade_out(20)
        path = clips_dir / f"clip_{idx+1}.wav"
        clip.export(path, format="wav")
        seg['orig_audio'] = path
        print(f"Audio clip {idx}: Cut from {seg['start']:.3f}s (frame {int(seg['start']*fps)}) to {seg['end']:.3f}s (frame {int(seg['end']*fps)}), Duration: {(seg['end']-seg['start']):.3f}s, Saved to: {path}")
    return segments

def generate_tts_audio(segments: list, base_dir: Path, model_cache_dir: Path, tts_choice: int, language: str) -> tuple[list, Path]:
    """Generates TTS audio for each segment, with filenames expected by paste_audio_segments."""
    tts_funcs = {1: f5_tts_gpu, 2: microsoft_tts, 3: coqui_tts, 4: fish_speech}
    # Check if the initial choice is F5-TTS and if any segment duration exceeds 12 seconds
    if tts_choice == 1:
        segment_too_long = False
        segment_too_short = False
        for idx, seg in enumerate(segments):
            # Calculate original duration based on start/end times (assuming they are floats in seconds)
            # Ensure keys exist before accessing
            if 'start' in seg and 'end' in seg and isinstance(seg['start'], (int, float)) and isinstance(seg['end'], (int, float)):
                 original_duration = seg['end'] - seg['start']
                 if original_duration > 12.0:
                    print(f"Warning: Segment {idx+1} (original duration: {original_duration:.2f}s) exceeds 12 seconds.")
                    segment_too_long = True
                    break # Found a long segment, no need to check further
                 if original_duration < 2.0:
                    print(f"Warning: Segment {idx+1} (original duration: {original_duration:.2f}s) is shorter then 3 seconds.")
                    segment_too_short = True
                    break # Found a long segment, no need to check further

        if segment_too_long or segment_too_short:
            print("Switching TTS choice from F5-TTS (1) to Fish Speech (4) due to long segment(s).")
            tts_choice = 4 # Switch to Fish Speech

    if tts_choice not in tts_funcs:
        raise ValueError("Invalid TTS choice") # Behavior relies on tts_choice potentially being 4 now
    tts_dir = base_dir / "edited_clips" / f"tts_{tts_choice}"
    tts_dir.mkdir(parents=True, exist_ok=True)
    start_time = time.time()
    clips_dir = base_dir / "clips" # TTS might use the original clips
    if tts_choice == 3:
        tts_funcs[tts_choice](segments, clips_dir, tts_dir, model_cache_dir, language=language)
    else:
        tts_funcs[tts_choice](segments, clips_dir, tts_dir, model_cache_dir) # This now correctly calls fish_speech if tts_choice was switched to 4
    print(f"TTS finished in {time.time() - start_time:.2f}s")

    tts_files = sorted(tts_dir.glob("*.wav"))
    if len(tts_files) != len(segments):
        raise RuntimeError(f"Mismatch between segments ({len(segments)}) and TTS outputs ({len(tts_files)})")
    for idx, (seg, file) in enumerate(zip(segments, tts_files)):
        new_tts_path = tts_dir / f"edited_{idx + 1}.wav"
        # Use str() for paths in shutil.move for broader compatibility
        shutil.move(str(file), str(new_tts_path))
        seg['tts_audio'] = new_tts_path  # Update the tts_audio path in the segment
        # Use str() for path in AudioSegment.from_file
        seg['new_dur'] = AudioSegment.from_file(str(new_tts_path)).duration_seconds
        # Ensure 'orig_audio' key exists and handle potential AttributeError if it's not a Path object
        orig_audio_stem = getattr(seg.get('orig_audio'), 'stem', f'segment_{idx+1}')
        print(f"Audio clip {orig_audio_stem}: TTS generated, Duration: {seg['new_dur']:.3f}s, Saved to: {new_tts_path}")
    return segments, tts_dir

def blend_edited_audio(orig_audio: Path, segments: list, tts_dir: Path, base_dir: Path, blend: bool, fps: float) -> Path:
    """Blends the original and TTS audio segments."""
    blended = base_dir / "audio" / "final_blended_audio.wav"
    paste_audio_segments(orig_audio, segments, tts_dir, blended, blend)
    print(f"Blended audio created: {blended}")
    return blended

def build_video_edit_plan(segments: list, duration: float) -> list:
    """Builds a plan for editing the video segments."""
    plan = []
    prev_end = 0.0
    out_time = 0.0
    for idx, seg in enumerate(segments):
        if seg['start'] > prev_end:
            dur = seg['start'] - prev_end
            plan.append({'type': 'copy', 'start': prev_end, 'dur': dur, 'out_start': out_time, 'out_dur': dur})
            out_time += dur
        if seg['new_dur'] <= 0:
            print(f"Warning: Skipping segment {idx} with invalid duration: {seg['new_dur']:.3f}s")
            continue
        plan.append({
            'type': 'edited',
            'start': seg['start'],
            'orig_dur': seg['end'] - seg['start'],
            'new_dur': seg['new_dur'],
            'out_start': out_time,
            'out_dur': seg['new_dur'],
            'idx': idx
        })
        out_time += seg['new_dur']
        prev_end = seg['end']
    if prev_end < duration:
        dur = duration - prev_end
        plan.append({'type': 'copy', 'start': prev_end, 'dur': dur, 'out_start': out_time, 'out_dur': dur})
    return plan

def process_video_segments(video_path: Path, base_dir: Path, segments: list, plan: list, fps: float, lipsync: bool, model_cache_dir: Path) -> list[Path]:
    """Processes the video segments according to the edit plan."""
    output_files = []
    edited_clips_dir = base_dir / "edited_clips"
    
    for i, item in enumerate(plan):
        out = edited_clips_dir / f"video_segment_{i:03d}.mp4"
        
        try:
            if item['type'] == 'copy':
                cmd = [
                    'ffmpeg', '-y',
                    '-ss', str(item['start']), '-i', str(video_path),
                    '-t', str(item['dur']),
                    '-c:v', 'libx264', '-preset', 'fast', '-an', 
                    '-pix_fmt', 'yuv420p',  # Ensure consistent pixel format
                    str(out)
                ]
                subprocess.run(cmd, check=True, capture_output=True)
            else:
                seg = segments[item['idx']]
                factor = item['orig_dur'] / item['new_dur'] if item['new_dur'] > 0 else 1.0
                
                # Choose the right interpolation method based on the speed factor
                tmp = edited_clips_dir / f"tmp_sped_up_{i:03d}.mp4"
                
                if factor > 4.0:
                    # For extreme speed-ups, use a two-step approach:
                    # 1. First extract frames at original speed
                    frames_dir = edited_clips_dir / f"frames_{i:03d}"
                    frames_dir.mkdir(exist_ok=True, parents=True)
                    
                    # Extract frames
                    subprocess.run([
                        'ffmpeg', '-y',
                        '-ss', str(item['start']), '-i', str(video_path),
                        '-t', str(item['orig_dur']),
                        '-vf', f"fps={fps}",
                        f"{frames_dir}/%04d.png"
                    ], check=True, capture_output=True)
                    
                    # Count frames and calculate frame selection interval
                    frames = list(sorted(frames_dir.glob("*.png")))
                    total_frames = len(frames)
                    
                    # Determine how many frames we need for the target duration
                    target_frames = int(item['new_dur'] * fps)
                    
                    if target_frames > 0 and total_frames > 0:
                        # Select frames at regular intervals
                        frame_interval = total_frames / target_frames
                        
                        # Create frame list file for selected frames
                        selected_frames = []
                        for j in range(target_frames):
                            frame_idx = min(int(j * frame_interval), total_frames - 1)
                            selected_frames.append(frames[frame_idx])
                        
                        # Create a temporary directory for selected frames
                        selected_dir = edited_clips_dir / f"selected_{i:03d}"
                        selected_dir.mkdir(exist_ok=True, parents=True)
                        
                        # Copy selected frames with sequential numbering
                        for j, frame in enumerate(selected_frames):
                            shutil.copy(frame, selected_dir / f"{j+1:04d}.png")
                        
                        # Create video from selected frames
                        subprocess.run([
                            'ffmpeg', '-y',
                            '-framerate', str(fps),
                            '-i', f"{selected_dir}/%04d.png",
                            '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                            '-preset', 'medium',
                            '-t', str(item['new_dur']),  # Enforce exact duration
                            str(tmp)
                        ], check=True, capture_output=True)
                        
                        # Clean up frame directories
                        shutil.rmtree(frames_dir)
                        shutil.rmtree(selected_dir)
                    else:
                        # Fallback to standard method if frame calculation failed
                        print(f"Warning: Frame calculation failed for segment {i}, using standard speed adjustment")
                        subprocess.run([
                            'ffmpeg', '-y',
                            '-ss', str(item['start']), '-i', str(video_path),
                            '-t', str(item['orig_dur']),
                            '-vf', f"setpts={1/factor}*PTS,minterpolate='mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1'",
                            '-c:v', 'libx264', '-preset', 'medium', 
                            '-pix_fmt', 'yuv420p',
                            '-t', str(item['new_dur']),  # Enforce exact duration
                            '-an', str(tmp)
                        ], check=True, capture_output=True)
                elif factor > 2.0:
                    # For moderate speed-ups, use motion interpolation
                    subprocess.run([
                        'ffmpeg', '-y',
                        '-ss', str(item['start']), '-i', str(video_path),
                        '-t', str(item['orig_dur']),
                        '-vf', f"setpts={1/factor}*PTS,minterpolate='mi_mode=mci:mc_mode=aobmc:me_mode=bidir'",
                        '-c:v', 'libx264', '-preset', 'medium', 
                        '-pix_fmt', 'yuv420p',
                        '-t', str(item['new_dur']),  # Enforce exact duration
                        '-an', str(tmp)
                    ], check=True, capture_output=True)
                else:
                    # For normal speed-ups, use simple frame interpolation
                    subprocess.run([
                        'ffmpeg', '-y',
                        '-ss', str(item['start']), '-i', str(video_path),
                        '-t', str(item['orig_dur']),
                        '-vf', f"setpts={1/factor}*PTS,fps={fps}",
                        '-c:v', 'libx264', '-preset', 'medium', 
                        '-pix_fmt', 'yuv420p',
                        '-t', str(item['new_dur']),  # Enforce exact duration
                        '-an', str(tmp)
                    ], check=True, capture_output=True)
                
                # Verify the output has exactly the expected duration
                tmp_duration = get_media_metadata(str(tmp), duration_only=True)
                if tmp_duration is not None and abs(tmp_duration - item['new_dur']) > 0.1:
                    print(f"Warning: Duration mismatch for segment {i}: expected {item['new_dur']:.3f}s, got {tmp_duration:.3f}s")
                    # Force exact duration with a trim if needed
                    fixed_tmp = edited_clips_dir / f"fixed_duration_{i:03d}.mp4"
                    subprocess.run([
                        'ffmpeg', '-y', '-i', str(tmp),
                        '-t', str(item['new_dur']),
                        '-c:v', 'copy', str(fixed_tmp)
                    ], check=True, capture_output=True)
                    tmp = fixed_tmp
                    
                if lipsync:
                    lip_in = edited_clips_dir / "lip_in"
                    lip_out = edited_clips_dir / "lip_out"
                    lip_in.mkdir(exist_ok=True, parents=True)
                    lip_out.mkdir(exist_ok=True, parents=True)
                    vid_in = lip_in / f"lip_input_video_{i:03d}.mp4"
                    aud_in = lip_in / f"lip_input_audio_{i:03d}.wav"
                    shutil.copy(tmp, vid_in)
                    shutil.copy(str(seg['tts_audio']), aud_in)
                    try:
                        run_wav2lip(
                            input_video=vid_in.name,
                            input_audio=aud_in.name,
                            input_path=str(lip_in),
                            output_path=str(lip_out),
                            model_cache_path=str(model_cache_dir),
                            checkpoint_file="wav2lip.pth",
                            docker_image="redlapla/wav2lip",
                            auto_pull=True
                        )
                        res = lip_out / "result_voice.mp4"
                        if res.exists():
                            lip_duration = get_media_metadata(media_path=str(res), duration_only=True)
                            if lip_duration and abs(lip_duration - seg['new_dur']) > 0.05:
                                fixed = edited_clips_dir / f"fixed_lipsync_{i:03d}.mp4"
                                subprocess.run([
                                    'ffmpeg', '-y',
                                    '-i', str(res),
                                    '-t', str(seg['new_dur']),
                                    '-c:v', 'libx264', '-preset', 'fast', '-an', str(fixed)
                                ], check=True, capture_output=True)
                                shutil.copy(fixed, out)
                            else:
                                shutil.copy(res, out)
                        else:
                            shutil.copy(tmp, out)
                    except Exception as e:
                        print(f"Wav2Lip processing failed for segment {i}: {e}, using original sped-up video")
                        shutil.copy(tmp, out)
                else:
                    shutil.copy(tmp, out)
        
        except Exception as e:
            print(f"Error processing segment {i}: {e}")
            # Create a fallback segment using a static frame
            try:
                fallback_frame = edited_clips_dir / f"fallback_frame_{i:03d}.jpg"
                fallback_dur = item['dur'] if item['type'] == 'copy' else item['new_dur']
                
                # Extract a single frame from the start of the segment
                subprocess.run([
                    'ffmpeg', '-y',
                    '-ss', str(item['start']), '-i', str(video_path),
                    '-frames:v', '1', '-q:v', '2',
                    str(fallback_frame)
                ], check=True, capture_output=True)
                
                # Create a video from the static frame
                subprocess.run([
                    'ffmpeg', '-y',
                    '-loop', '1', '-i', str(fallback_frame),
                    '-t', str(fallback_dur),
                    '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                    '-preset', 'fast', '-an', str(out)
                ], check=True, capture_output=True)
                
                print(f"Created fallback segment for segment {i}")
            except Exception as fallback_error:
                print(f"Fallback creation failed for segment {i}: {fallback_error}")
                # Create an empty black video as last resort
                subprocess.run([
                    'ffmpeg', '-y',
                    '-f', 'lavfi', '-i', 'color=black:s=1920x1080:r=30',
                    '-t', str(item['dur'] if item['type'] == 'copy' else item['new_dur']),
                    '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                    '-preset', 'fast', '-an', str(out)
                ], check=True, capture_output=True)
                
                print(f"Created black fallback segment for segment {i}")
        
        output_files.append(out)
    
    return output_files

def concatenate_and_merge_video(base_dir: Path, output_files: list[Path], blended_audio: Path, video_path: Path, output_dir: Path) -> str:
    """Concatenates the edited video segments and merges with the blended audio."""
    list_file = base_dir / "edited_clips" / "concat_list.txt"
    with open(list_file, 'w') as lf:
        for p in output_files:
            lf.write(f"file '{p.as_posix()}'\n")
    final = output_dir / f"{video_path.stem}_edited.mp4"
    try:
        subprocess.run([
            'ffmpeg', '-y', '-f', 'concat', '-safe', '0',
            '-i', str(list_file),
            '-i', str(blended_audio),
            '-c:v', 'libx264', '-preset', 'medium',
            '-c:a', 'aac', '-q:a', '2',
            '-map', '0:v:0', '-map', '1:a:0',
            str(final)
        ], check=True, capture_output=True)
        print(f"Created final video: {final}")
    except subprocess.CalledProcessError as e:
        print(f"Concatenation failed: {e}")
        shutil.copyfile(str(video_path), str(final))

    final_duration = get_media_metadata(media_path=str(final), duration_only=True)
    print(f"Final video duration: {final_duration:.3f}s")
    return str(final)

def edit_speech(
    video_path: str,
    tts_choice: int = 3,
    blend: bool = True,
    lipsync: bool = False,
    language: str = "en"
) -> str:
    video_path_obj = Path(video_path).resolve()
    base_dir, output_dir, model_cache_dir = setup_directories(video_path_obj)

    adjusted_transcript = prepare_transcripts(video_path_obj, base_dir)

    segments = compute_edited_segments(video_path_obj, base_dir, adjusted_transcript)

    orig_audio = extract_original_audio(video_path_obj, base_dir)

    fps, duration = get_video_metadata(video_path_obj)

    segments = align_segments_to_silence(segments, orig_audio, duration)

    segments = process_original_audio_clips(segments, orig_audio, base_dir, fps)

    segments, tts_dir = generate_tts_audio(segments, base_dir, model_cache_dir, tts_choice, language)

    blended_audio = blend_edited_audio(orig_audio, segments, tts_dir, base_dir, blend, fps)

    plan = build_video_edit_plan(segments, duration)

    output_files = process_video_segments(video_path_obj, base_dir, segments, plan, fps, lipsync, model_cache_dir)

    final_video_path = concatenate_and_merge_video(base_dir, output_files, blended_audio, video_path_obj, output_dir)

    return final_video_path