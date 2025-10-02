import cv2
import easyocr
import json
import os
import subprocess
from difflib import SequenceMatcher
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoImageProcessor, AutoModelForImageClassification
from collections import Counter
from PIL import Image, ImageFont, ImageDraw
import requests
from collections import Counter, defaultdict
from Levenshtein import distance as levenshtein_distance
from moviepy.editor import VideoFileClip, concatenate_videoclips
import textwrap
from sklearn.cluster import KMeans

# --- Helper Functions ---

def get_video_metadata(video_path):
    """Get video frame count and duration using ffprobe, with OpenCV fallback."""
    
    # Try ffprobe first
    try:
        cmd = [
            'ffprobe', '-v', 'error', '-select_streams', 'v:0',
            '-show_entries', 'stream=nb_frames:format=duration',
            '-of', 'csv=p=0', video_path
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        lines = result.stdout.strip().split('\n')
        
        frames = int(lines[0]) if lines[0] != 'N/A' else None
        duration = float(lines[1]) if len(lines) > 1 else None
        
        if frames and duration:
            return frames, duration
            
    except (subprocess.CalledProcessError, ValueError, IndexError):
        pass
    
    # Fallback to OpenCV
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    duration = frames / fps if fps > 0 else None
    cap.release()
    
    if not frames or not duration:
        raise RuntimeError("Unable to determine video metadata")
    
    return frames, duration


def time_to_seconds(t_str):
    """Convert HH:MM:SS,mmm to seconds."""
    try:
        time_part, ms_part = t_str.split(',')
        h, m, s = map(int, time_part.split(':'))
        return h * 3600 + m * 60 + s + int(ms_part) / 1000
    except ValueError as e:
        raise ValueError(f"Invalid timestamp format: {t_str}. Expected HH:MM:SS,mmm") from e

def seconds_to_time(s):
    """Convert seconds to HH:MM:SS format."""
    h, remainder = divmod(int(s), 3600) 
    m, s = divmod(remainder, 60) 
    return f"{h:02d}:{m:02d}:{s:02d}"

# --- OCR Functions ---

def read_frame_text(reader, cap, frame_num, ocr_cache):
    if frame_num in ocr_cache:
        return ocr_cache[frame_num]['text'], ocr_cache[frame_num]['results'], ocr_cache[frame_num]['frame']
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
    ret, frame = cap.read()
    if not ret:
        return "", [], None
    results = reader.readtext(frame, detail=1, paragraph=False)
    text = " ".join([res[1] for res in results])
    ocr_cache[frame_num] = {'text': text, 'results': results, 'frame': frame}
    return text, results, frame

def find_nearest_cached_frame(frame, cached_frames):
    if not cached_frames:
        return None
    return min(cached_frames, key=lambda x: abs(x - frame))

def binary_search_boundary(cap, reader, target_text, start, end, direction, sim_thresh, ocr_cache):
    low, high = start, end
    last_good = low if direction == "backward" else high
    while low <= high:
        mid = (low + high) // 2
        text, _, _ = read_frame_text(reader, cap, mid, ocr_cache)
        sim = SequenceMatcher(None, text, target_text).ratio()
        print(f"  Binary {direction} {mid}: sim={sim:.2f}")
        if sim >= sim_thresh:
            last_good = mid
            if direction == "backward":
                high = mid - 1
            else:
                low = mid + 1
        else:
            if direction == "backward":
                low = mid + 1
            else:
                high = mid - 1
    return last_good

def compute_iou(box1, box2):
    """Calculate Intersection over Union (IoU) between two bounding boxes."""
    x1, y1 = box1[0]
    x2, y2 = box1[2]
    x3, y3 = box2[0]
    x4, y4 = box2[2]
    
    xi1, yi1 = max(x1, x3), max(y1, y3)
    xi2, yi2 = min(x2, x4), min(y2, y4)
    
    inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    box1_area = (x2 - x1) * (y2 - y1)
    box2_area = (x4 - x3) * (y4 - y3)
    union_area = box1_area + box2_area - inter_area
    
    return inter_area / union_area if union_area > 0 else 0

def group_by_text_similarity(detections, text_sim_threshold):
    """Group detections by text similarity using SequenceMatcher."""
    grouped = defaultdict(list)
    for box, text, conf in detections:
        matched = False
        for key in list(grouped.keys()):
            sim = SequenceMatcher(None, text, key).ratio()
            if sim >= text_sim_threshold:
                grouped[key].append((box, text, conf))
                matched = True
                break
        if not matched:
            grouped[text].append((box, text, conf))
    return grouped

def filter_infrequent_groups(grouped, total_detections):
    """Filter out text groups that appear too infrequently."""
    min_occurrences = max(1, total_detections // (len(grouped) * 5) if grouped else 0)
    return {k: v for k, v in grouped.items() if len(v) >= min_occurrences}

def cluster_spatially(instances, iou_threshold):
    """Cluster detections within a text group by spatial proximity."""
    instances.sort(key=lambda x: x[2], reverse=True)  # Sort by confidence
    clusters = []
    for box, text, conf in instances:
        merged = False
        for i, (m_box, m_text, m_conf, m_count) in enumerate(clusters):
            if compute_iou(box, m_box) >= iou_threshold:
                new_count = m_count + 1
                new_box = [
                    [(m_box[j][0] * m_count + box[j][0]) / new_count,
                     (m_box[j][1] * m_count + box[j][1]) / new_count]
                    for j in range(4)
                ]
                new_conf = (m_conf * m_count + conf) / new_count
                clusters[i] = (new_box, m_text, new_conf, new_count)
                merged = True
                break
        if not merged:
            clusters.append((box, text, conf, 1))
    return clusters

def get_bbox_metrics(box):
    """Calculate area and rectangle coordinates of a bounding box."""
    x_coords = [p[0] for p in box]
    y_coords = [p[1] for p in box]
    area = (max(x_coords) - min(x_coords)) * (max(y_coords) - min(y_coords))
    return area if area > 0 else 0.0, (min(x_coords), min(y_coords), max(x_coords), max(y_coords))

def remove_overlapping_detections(stabilized, containment_threshold=0.85):
    """Remove overlapping detections, keeping the longer text or larger box."""
    stabilized.sort(key=lambda x: (get_bbox_metrics(x[0])[0], len(x[1]), x[2]), reverse=True)
    final = []
    for current_box, current_text, current_conf in stabilized:
        area_current, (c_min_x, c_min_y, c_max_x, c_max_y) = get_bbox_metrics(current_box)
        is_suppressed = False
        for existing_box, existing_text, _ in final:
            e_min_x, e_min_y, e_max_x, e_max_y = get_bbox_metrics(existing_box)[1]
            inter_min_x, inter_min_y = max(c_min_x, e_min_x), max(c_min_y, e_min_y)
            inter_max_x, inter_max_y = min(c_max_x, e_max_x), min(c_max_y, e_max_y)
            inter_area = max(0, inter_max_x - inter_min_x) * max(0, inter_max_y - inter_min_y)

            if inter_area > 0:
                if (current_text == existing_text or
                    (current_text in existing_text and len(current_text) < len(existing_text)) or
                    (area_current > 0 and inter_area / area_current > containment_threshold) or
                    (area_current == 0)):
                    is_suppressed = True
                    break
        if not is_suppressed:
            final.append((current_box, current_text, current_conf))
    return final

def compute_stabilized_detections(all_detections_list, text_sim_threshold=0.9, iou_threshold=0.5):
    """
    Computes stabilized detections by merging similar text across the slide, removing overlapping
    detections where one text is a substring of another, keeping the longer text.

    Args:
        all_detections_list: List of (box, text, conf) detections from all frames
        text_sim_threshold: Similarity threshold for text similarity
        iou_threshold: IoU threshold for bounding box overlap

    Returns:
        List of stabilized (box, text, conf) detections
    """
    if not all_detections_list:
        return []

    # Group detections by text similarity
    grouped = group_by_text_similarity(all_detections_list, text_sim_threshold)
    grouped = filter_infrequent_groups(grouped, len(all_detections_list))

    # Cluster spatially and stabilize detections
    stabilized = []
    for instances in grouped.values():
        clusters = cluster_spatially(instances, iou_threshold)
        for m_box, _, m_conf, _ in clusters:
            text_counts = Counter(inst[1] for inst in instances)
            most_common_text = text_counts.most_common(1)[0][0]
            stabilized.append((m_box, most_common_text, m_conf))

    # Remove overlapping or redundant detections
    return remove_overlapping_detections(stabilized)

def compute_frame_specific_detections(cached_frames, ocr_cache, stabilized_dets, iou_threshold=0.5):
    """
    Maps stabilized detections to specific frames where they actually appear.

    Args:
        cached_frames: List of frame numbers with OCR data
        ocr_cache: Dictionary mapping frames to OCR results
        stabilized_dets: List of stabilized (box, text, conf) detections
        iou_threshold: IoU threshold for detection matching

    Returns:
        Dictionary mapping frame numbers to their stabilized detections
    """
    frame_detections = {}
    for frame_num in cached_frames:
        frame_detections[frame_num] = []
        raw_detections = ocr_cache[frame_num]['results']
        for stable_box, stable_text, stable_conf in stabilized_dets:
            for raw_box, _, _ in raw_detections:
                if compute_iou(stable_box, raw_box) >= iou_threshold:
                    frame_detections[frame_num].append((stable_box, stable_text, stable_conf))
                    break
    return frame_detections

def get_slide_boundaries(cap, reader, target_frame, total_frames, fps, ocr_fps, sim_thresh, ocr_cache):
    """Determine the start and end frames of a slide based on text similarity."""
    frame_skip = max(1, int(fps / ocr_fps))
    target_text, _, _ = read_frame_text(reader, cap, target_frame, ocr_cache)

    # Backward search for slide start
    slide_start = target_frame
    for frm in range(target_frame, -1, -frame_skip):
        if frm <= 0:
            slide_start = 0
            break
        text, _, _ = read_frame_text(reader, cap, frm, ocr_cache)
        sim = SequenceMatcher(None, text, target_text).ratio() if text and target_text else 0.0
        if sim < sim_thresh or (not text and target_text):
            break
        slide_start = frm
    if slide_start > 0:
        slide_start = binary_search_boundary(cap, reader, target_text, max(0, slide_start - frame_skip), slide_start, "backward", sim_thresh, ocr_cache)

    # Forward search for slide end
    slide_end = target_frame
    for frm in range(target_frame, total_frames, frame_skip):
        if frm >= total_frames - 1:
            slide_end = total_frames - 1
            break
        text, _, _ = read_frame_text(reader, cap, frm, ocr_cache)
        sim = SequenceMatcher(None, text, target_text).ratio() if text and target_text else 0.0
        if sim < sim_thresh or (not text and target_text):
            break
        slide_end = frm
    if slide_end < total_frames - 1:
        slide_end = binary_search_boundary(cap, reader, target_text, slide_end, min(total_frames - 1, slide_end + frame_skip), "forward", sim_thresh, ocr_cache)

    return slide_start, slide_end

def generate_video(cap, slide_start, slide_end, fps, dets_by_frame, cached_frames, output_path):
    """Generate an annotated video for the slide."""
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
    cap.set(cv2.CAP_PROP_POS_FRAMES, slide_start)
    for frm in range(slide_start, slide_end + 1):
        ret, frame = cap.read()
        if not ret:
            continue
        nearest_frame = find_nearest_cached_frame(frm, cached_frames)
        detections = dets_by_frame.get(frm, dets_by_frame.get(nearest_frame, []))
        ann_frame = frame.copy()
        for b, t, _ in detections:
            tl, br = tuple(map(int, b[0])), tuple(map(int, b[2]))
            cv2.rectangle(ann_frame, tl, br, (0, 255, 0), 2)
            cv2.putText(ann_frame, t, (tl[0], tl[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
        cv2.putText(ann_frame, seconds_to_time(frm / fps), (width - 150, height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        out.write(ann_frame)
    out.release()

def extract_and_annotate_slide(video_path, timestamp, sim_thresh=0.7, ocr_fps=2, generate_annotated_video=True, generate_raw_outputs=False):
    """
    Extract and annotate a slide with stabilized detections.

    Args:
        video_path: Path to the video file
        timestamp: Target timestamp to extract the slide
        sim_thresh: Similarity threshold for slide boundary detection
        ocr_fps: Frames per second for OCR processing
        generate_annotated_video: Whether to generate an annotated video
        generate_raw_outputs: Whether to generate raw detection outputs

    Returns:
        Path to JSON file, representative frame data, target frame number
    """
    t_sec = time_to_seconds(timestamp)
    total_frames, total_duration = get_video_metadata(video_path)
    fps = total_frames / total_duration if total_duration > 0 else 30
    target_frame = max(0, min(int(round(t_sec * fps)), total_frames - 1))

    if t_sec > total_duration:
        raise ValueError(f"Timestamp exceeds video duration: {seconds_to_time(total_duration)}")

    reader = easyocr.Reader(['en'], gpu=True)
    cap = cv2.VideoCapture(video_path)
    ocr_cache = {}

    # Determine slide boundaries
    slide_start, slide_end = get_slide_boundaries(cap, reader, target_frame, total_frames, fps, ocr_fps, sim_thresh, ocr_cache)

    # Ensure key frames are cached
    extra_frames = [slide_start, (slide_start + slide_end) // 2, slide_end]
    for frm in extra_frames:
        if frm not in ocr_cache:
            read_frame_text(reader, cap, frm, ocr_cache)
    cached_frames = sorted([f for f in ocr_cache if slide_start <= f <= slide_end])

    # Stabilize detections
    all_cached_dets = [det for frm in cached_frames for det in ocr_cache[frm]['results']]
    stabilized_dets = compute_stabilized_detections(all_cached_dets)
    stabilized_dets_by_frame = compute_frame_specific_detections(cached_frames, ocr_cache, stabilized_dets)

    # Prepare output paths
    base = os.path.splitext(os.path.basename(video_path))[0]
    base_folder = os.path.join("intermediate", base, f"slide_{seconds_to_time(slide_start/fps).replace(':','-')}_{seconds_to_time(slide_end/fps).replace(':','-')}")
    os.makedirs(base_folder, exist_ok=True)
    stabilized_json = os.path.join(base_folder, "detections.json")
    stabilized_video = os.path.join(base_folder, "annotated.mp4") if generate_annotated_video else None

    # Generate annotated video
    if generate_annotated_video:
        generate_video(cap, slide_start, slide_end, fps, stabilized_dets_by_frame, cached_frames, stabilized_video)

    # Compile detections data
    detections_stabilized = []
    for frm in range(slide_start, slide_end + 1):
        if frm in stabilized_dets_by_frame:
            detections = stabilized_dets_by_frame[frm]
            detections_stabilized.append({
                "frame": frm,
                "timestamp": frm / fps,
                "time_str": seconds_to_time(frm / fps),
                "detections": [{"text": t, "confidence": float(c), "bbox": [[float(p[0]), float(p[1])] for p in b]} for b, t, c in detections]
            })

    slide_info = {
        "input_video": video_path,
        "target_timestamp": timestamp,
        "slide_start": slide_start,
        "slide_end": slide_end,
        "slide_start_time": slide_start / fps,
        "slide_end_time": slide_end / fps,
        "duration": (slide_end - slide_start) / fps,
        "output_video": stabilized_video,
        "detections": detections_stabilized
    }

    with open(stabilized_json, 'w') as f:
        json.dump(slide_info, f, indent=2)

    representative_dets = stabilized_dets_by_frame.get(target_frame, [])
    frame_data = {"detections": [{"text": t, "bbox": b} for b, t, _ in representative_dets]}

    cap.release()
    return stabilized_json, frame_data, target_frame
    
# --- Font and Color Functions ---
    

# Constants
RENDER_TEXT_PADDING_LEFT = 5
FRAME_EDGE_WRAP_MARGIN = 10
DEFAULT_FONT_SIZE = 20
DEFAULT_FONT_NAME = "Arial"

# Global font cache and model - loaded once
_font_cache = {}
_font_processor = None
_font_model = None
_font_url_mapping = {}

def init_font_system(font_url_mapping_path='./fonts/font_url_mapping.json'):
    """Initialize font system once"""
    global _font_processor, _font_model, _font_url_mapping
    
    # Load font mapping
    if os.path.exists(font_url_mapping_path):
        with open(font_url_mapping_path, 'r') as f:
            _font_url_mapping = json.load(f)
    else:
        print(f"[FONT] Font URL mapping not found at {font_url_mapping_path}")
        _font_url_mapping = {}
    
    # Load font identification model
    try:
        _font_processor = AutoImageProcessor.from_pretrained("gaborcselle/font-identifier")
        _font_model = AutoModelForImageClassification.from_pretrained("gaborcselle/font-identifier")
        _font_processor.use_fast = True
        print("[FONT] Font identification model loaded successfully")
    except Exception as e:
        print(f"[FONT] Could not load font identification model: {e}")

def get_cached_font(font_name, size):
    """Get font with caching"""
    cache_key = (font_name, size)
    if cache_key in _font_cache:
        return _font_cache[cache_key]
    
    font_path = get_font_path(font_name, _font_url_mapping)
    try:
        if os.path.exists(font_path):
            font = ImageFont.truetype(font_path, size)
        else:
            font = ImageFont.load_default()
    except Exception:
        font = ImageFont.load_default()
    
    _font_cache[cache_key] = font
    return font

# Keep existing utility functions
def get_font_path(font_name, font_url_mapping, font_dir="fonts"):
    os.makedirs(font_dir, exist_ok=True)
    font_path = os.path.join(font_dir, f"{font_name}.ttf")

    if os.path.exists(font_path):
        print(f"[INFO] Using font from fonts/ folder: {font_path}")
        return font_path

    url = font_url_mapping.get(font_name)
    if not url:
        print(f"[INFO] Font {font_name} not found in URL mapping. Falling back to Arial font.")
        return os.path.join(font_dir, "Arial.ttf")

    print(f"[INFO] Downloading font: {font_name}")
    try:
        import requests
        response = requests.get(url)
        if "text/html" in response.headers.get("Content-Type", ""):
            print(f"[ERROR] Expected TTF file, but got HTML for {font_name}. Skipping download.")
            return os.path.join(font_dir, "Arial.ttf")
        else:
            with open(font_path, 'wb') as f:
                f.write(response.content)
            print(f"[INFO] Downloaded font {font_name} successfully.")
            return font_path
    except Exception as e:
        print(f"[ERROR] Downloading font error: {e}")
        return os.path.join(font_dir, "Arial.ttf")

def get_dominant_color_kmeans(pixels, k=1, convert_bgr_to_rgb=False):
    if pixels is None or len(pixels) == 0:
        return None
    
    pixels_array = np.array(pixels, dtype=np.float32)
    if pixels_array.shape[0] == 0:
        return None

    actual_k = min(k, pixels_array.shape[0])
    
    try:
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
        _, labels, centers = cv2.kmeans(pixels_array, actual_k, None, criteria, 10, cv2.KMEANS_PP_CENTERS)
        
        counts = np.bincount(labels.flatten())
        dominant_center = centers[np.argmax(counts)]
        
        if convert_bgr_to_rgb:
            return (int(dominant_center[2]), int(dominant_center[1]), int(dominant_center[0]))
        else:
            return (int(dominant_center[0]), int(dominant_center[1]), int(dominant_center[2]))

    except:
        if pixels_array.size > 0:
            mean_color = np.mean(pixels_array, axis=0)
            if convert_bgr_to_rgb:
                return (int(mean_color[2]), int(mean_color[1]), int(mean_color[0]))
            else:
                return tuple(map(int, mean_color))
        return None

def get_background_color_from_corners(roi, corner_size_percent=0.15):
    if roi is None or roi.size == 0:
        return None

    h, w = roi.shape[:2]
    corner_h = max(1, int(h * corner_size_percent))
    corner_w = max(1, int(w * corner_size_percent))

    corners = [
        roi[0:corner_h, 0:corner_w],
        roi[0:corner_h, w-corner_w:w],
        roi[h-corner_h:h, 0:corner_w],
        roi[h-corner_h:h, w-corner_w:w]
    ]
    
    all_corner_pixels = np.vstack([corner.reshape(-1, 3) for corner in corners])
    return get_dominant_color_kmeans(all_corner_pixels, k=2)

def color_distance(c1_bgr, c2_bgr):
    return np.linalg.norm(np.array(c1_bgr, dtype=np.float64) - np.array(c2_bgr, dtype=np.float64))

def create_mask_and_y_values(gray, invert=False):
    if invert:
        gray = cv2.bitwise_not(gray)
    
    blurred = cv2.GaussianBlur(gray, (7, 7), 0)
    thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 21, 5)
    
    contours, hierarchy = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros_like(thresh)
    y_values = []
    
    if hierarchy is not None and len(contours) > 0:
        hierarchy = hierarchy[0]
        for idx, contour in enumerate(contours):
            if hierarchy[idx][3] == -1 and cv2.contourArea(contour) > 50:
                cv2.drawContours(mask, [contour], -1, 255, cv2.FILLED)
                x, y, w, h = cv2.boundingRect(contour)
                y_values.extend([y, y + h])
                
                child_idx = hierarchy[idx][2]
                while child_idx != -1:
                    if cv2.contourArea(contours[child_idx]) > 25:
                        cv2.drawContours(mask, [contours[child_idx]], -1, 0, cv2.FILLED)
                    child_idx = hierarchy[child_idx][0]
    
    return mask, y_values

def extract_text_color(roi, mask):
    if roi is None or roi.size == 0 or mask is None or mask.size == 0:
        return (0, 0, 0)

    try:
        dominant_bg_bgr = get_background_color_from_corners(roi)
        
        kernel = np.ones((3, 3), np.uint8)
        eroded_mask = cv2.erode(mask, kernel, iterations=1)
        text_pixels_bgr = roi[eroded_mask == 255]
        
        if text_pixels_bgr.size == 0:
            text_pixels_bgr = roi[mask == 255]
            if text_pixels_bgr.size == 0:
                return (0, 0, 0)

        if dominant_bg_bgr is not None:
            filtered = [p for p in text_pixels_bgr if color_distance(p, dominant_bg_bgr) > 50]
            if filtered:
                text_pixels_bgr = np.array(filtered)

        dominant_text_bgr = get_dominant_color_kmeans(text_pixels_bgr, k=3)
        
        if dominant_text_bgr:
            return (dominant_text_bgr[2], dominant_text_bgr[1], dominant_text_bgr[0])
        elif text_pixels_bgr.size > 0:
            avg_bgr = np.mean(text_pixels_bgr, axis=0).astype(int)
            return (int(avg_bgr[2]), int(avg_bgr[1]), int(avg_bgr[0]))
        return (0, 0, 0)

    except:
        return (0, 0, 0)

def extract_text_properties(roi, frame_idx, output_dir="masks", save_files=False):
    if roi is None or roi.size == 0:
        return (0, 0, 0), 20

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    mask, y_values = create_mask_and_y_values(gray)
    text_color_rgb = extract_text_color(roi, mask)
    
    # Check if colors are too similar
    dominant_bg_bgr = get_background_color_from_corners(roi)
    if dominant_bg_bgr is not None:
        text_color_bgr = (text_color_rgb[2], text_color_rgb[1], text_color_rgb[0])
        if color_distance(text_color_bgr, dominant_bg_bgr) < 50:
            mask, y_values = create_mask_and_y_values(gray, invert=True)
            text_color_rgb = extract_text_color(roi, mask)

    # Calculate font size
    if y_values:
        y_values.sort()
        x_height = np.percentile(y_values, 80) - np.percentile(y_values, 20)
        font_size = int(x_height * 1.6) # Approximate font size based on x-height
    else:
        font_size = 20

    if save_files:
        os.makedirs(output_dir, exist_ok=True)
        cv2.imwrite(f"{output_dir}/mask_{frame_idx}.png", mask)

    return text_color_rgb, font_size

def analyze_fonts_and_sizes(video_path, frame_data, target_frame):
    if not isinstance(frame_data, dict) or 'detections' not in frame_data:
        raise ValueError("frame_data must be a dictionary containing a 'detections' key")
    
    try:
        target_frame = int(target_frame)
    except:
        raise ValueError(f"target_frame must be a numeric value, got {target_frame}")
    
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
    ret, frame = cap.read()
    cap.release()
    
    if not ret:
        raise ValueError(f"Could not read frame {target_frame} from {video_path}")
    
    text_style_map = {}
    
    for detection in frame_data['detections']:
        text = detection['text'].strip()
        if not text or text in text_style_map:
            continue
        
        bbox = detection['bbox']
        x_min = min([point[0] for point in bbox])
        x_max = max([point[0] for point in bbox])
        y_min = min([point[1] for point in bbox])
        y_max = max([point[1] for point in bbox])
        roi = frame[int(y_min):int(y_max), int(x_min):int(x_max)]
        
        if roi.size == 0:
            continue
        
        color, font_size = extract_text_properties(roi, f"{target_frame}_{text}", save_files=True)
        text_style_map[text] = {"color": color, "font_size": font_size}
    
    return text_style_map

def find_nearest_cached_frame(frame_idx, cached_frames):
    """Find the nearest cached frame"""
    if not cached_frames:
        return None
    return min(cached_frames, key=lambda x: abs(x - frame_idx))

def identify_font_for_text(text, frame_data, target_frame, video_path, width, height):
    """Identify font for specific text"""
    global _font_processor, _font_model
    
    if not _font_processor or not _font_model:
        return DEFAULT_FONT_NAME
    
    for det_info in frame_data.get('detections', []):
        if det_info.get('text', '').strip() != text:
            continue
            
        bbox = det_info.get('bbox')
        if not bbox:
            continue
            
        try:
            # Extract ROI
            bbox_points = np.array(bbox)
            x_min, y_min = bbox_points.min(axis=0)
            x_max, y_max = bbox_points.max(axis=0)
            
            cap = cv2.VideoCapture(video_path)
            cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
            ret, frame = cap.read()
            cap.release()
            
            if not ret:
                continue
            
            roi = frame[int(y_min):int(y_max), int(x_min):int(x_max)]
            if roi.size == 0:
                continue
            
            # Identify font
            roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(roi_rgb)
            inputs = _font_processor(images=pil_image, return_tensors="pt")
            
            with torch.no_grad():
                outputs = _font_model(**inputs)
            
            pred_font = _font_model.config.id2label[outputs.logits.argmax(-1).item()]
            print(f"[FONT] Identified font for '{text}': {pred_font}")
            return pred_font
            
        except Exception as e:
            print(f"[FONT] Font identification failed for '{text}': {e}")
            continue
    
    return DEFAULT_FONT_NAME

def calculate_text_dimensions(text, font, wrap_chars):
    """Calculate dimensions of wrapped text with accurate height and width."""
    from textwrap import wrap
    lines = wrap(text, width=wrap_chars)
    if not lines:
        return [], 0, 0

    try:
        ascent, descent = font.getmetrics()
    except:
        ascent = int(font.size * 0.8)  # Fallback estimation
        descent = int(font.size * 0.2)

    line_height = ascent + descent
    line_spacing = line_height + max(2, int(ascent * 0.2))

    # Calculate total height
    if len(lines) == 1:
        text_height = line_height
    else:
        text_height = (len(lines) - 1) * line_spacing + line_height

    # Calculate maximum width using getbbox
    try:
        text_width = max(font.getbbox(line)[2] - font.getbbox(line)[0] for line in lines)
    except AttributeError:
        # Fallback for older Pillow versions
        text_width = max(font.getsize(line)[0] for line in lines)

    return lines, text_width, text_height

def render_text(frame, text, bbox, properties):
    """Streamlined text rendering function with proper centering and no clipping."""
    if not text.strip():
        return frame
    
    # Extract properties
    color = properties.get("color", (0, 0, 0))
    font_size = properties.get("font_size", DEFAULT_FONT_SIZE)
    font_name = properties.get("font_name", DEFAULT_FONT_NAME)
    
    # Get font
    font = get_cached_font(font_name, font_size)
    
    # Calculate positioning
    bbox_points = np.array(bbox)
    x_min, y_min = bbox_points.min(axis=0).astype(int)
    x_max, y_max = bbox_points.max(axis=0).astype(int)
    
    frame_h, frame_w = frame.shape[:2]
    
    # Calculate wrap width
    text_start_x = x_min + RENDER_TEXT_PADDING_LEFT
    available_width = frame_w - text_start_x - FRAME_EDGE_WRAP_MARGIN
    char_width = font_size / 2.0
    wrap_chars = max(5, int(available_width / char_width)) if available_width > 0 else 15
    
    # Get wrapped text and dimensions
    lines, text_width, text_height = calculate_text_dimensions(text, font, wrap_chars)
    
    if not lines or text_width <= 0 or text_height <= 0:
        return frame
    
    try:
        # Create text image with exact size
        text_img = Image.new('RGBA', (text_width, text_height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(text_img)
        
        # Calculate line spacing (consistent with dimension calculation)
        try:
            ascent, descent = font.getmetrics()
            line_spacing = ascent + descent + max(2, int(ascent * 0.2))
        except:
            line_spacing = int(font_size * 1.25)
        
        # Draw each line
        for i, line in enumerate(lines):
            y_pos = i * line_spacing
            draw.text((0, y_pos), line, font=font, fill=(*color, 255))
        
        # Convert to OpenCV format and composite
        text_cv = cv2.cvtColor(np.array(text_img), cv2.COLOR_RGBA2BGRA)
        alpha = text_cv[:, :, 3] / 255.0
        
        # Calculate final position for vertical centering
        box_height = y_max - y_min
        composite_x = text_start_x
        composite_y = y_min + (box_height - text_height) // 2
        
        # Composite onto frame
        composite_text_on_frame(frame, text_cv, alpha, composite_x, composite_y)
        
    except Exception as e:
        print(f"[RENDER] Error rendering text '{text[:20]}...': {e}")
        # Fallback to OpenCV
        opencv_text_fallback(frame, lines[0] if lines else text, 
                           (text_start_x, y_min + (y_max - y_min) // 2), 
                           color, font_size)
    
    return frame
def composite_text_on_frame(frame, text_cv, alpha, x_offset, y_offset):
    """Composite text onto frame with bounds checking"""
    frame_h, frame_w = frame.shape[:2]
    text_h, text_w = text_cv.shape[:2]
    
    # Calculate valid regions
    x_start = max(0, x_offset)
    y_start = max(0, y_offset)
    x_end = min(frame_w, x_offset + text_w)
    y_end = min(frame_h, y_offset + text_h)
    
    if x_end <= x_start or y_end <= y_start:
        return
    
    # Calculate slices
    text_x_start = max(0, -x_offset)
    text_y_start = max(0, -y_offset)
    text_x_end = text_x_start + (x_end - x_start)
    text_y_end = text_y_start + (y_end - y_start)
    
    # Get regions
    frame_region = frame[y_start:y_end, x_start:x_end]
    text_region = text_cv[text_y_start:text_y_end, text_x_start:text_x_end, :3]
    alpha_region = alpha[text_y_start:text_y_end, text_x_start:text_x_end]
    
    # Blend
    for c in range(3):
        frame_region[:, :, c] = ((1.0 - alpha_region) * frame_region[:, :, c] + 
                               alpha_region * text_region[:, :, c])

def opencv_text_fallback(frame, text, position, color, font_size):
    """OpenCV fallback rendering"""
    try:
        font_scale = font_size / 30.0
        bgr_color = (color[2], color[1], color[0])
        cv2.putText(frame, text, position, cv2.FONT_HERSHEY_SIMPLEX, 
                   font_scale, bgr_color, 1, cv2.LINE_AA)
    except Exception as e:
        print(f"[RENDER] OpenCV fallback failed: {e}")

def render_text(frame, text, bbox, properties):
    """Streamlined text rendering function with proper centering and no clipping."""
    if not text.strip():
        return frame
    
    # Extract properties
    color = properties.get("color", (0, 0, 0))
    font_size = properties.get("font_size", DEFAULT_FONT_SIZE)
    font_name = properties.get("font_name", DEFAULT_FONT_NAME)
    
    # Get font
    font = get_cached_font(font_name, font_size)
    
    # Calculate positioning
    bbox_points = np.array(bbox)
    x_min, y_min = bbox_points.min(axis=0).astype(int)
    x_max, y_max = bbox_points.max(axis=0).astype(int)
    
    frame_h, frame_w = frame.shape[:2]
    
    # Calculate wrap width
    text_start_x = x_min + RENDER_TEXT_PADDING_LEFT
    available_width = frame_w - text_start_x - FRAME_EDGE_WRAP_MARGIN
    char_width = font_size / 2.0
    wrap_chars = max(5, int(available_width / char_width)) if available_width > 0 else 15
    
    # Get wrapped text and dimensions
    lines, text_width, text_height = calculate_text_dimensions(text, font, wrap_chars)
    
    if not lines or text_width <= 0 or text_height <= 0:
        return frame
    
    try:
        # Create text image with exact size
        text_img = Image.new('RGBA', (text_width, text_height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(text_img)
        
        # Calculate line spacing (consistent with dimension calculation)
        try:
            ascent, descent = font.getmetrics()
            line_spacing = ascent + descent + max(2, int(ascent * 0.2))
        except:
            line_spacing = int(font_size * 1.25)
        
        # Draw each line
        for i, line in enumerate(lines):
            y_pos = i * line_spacing
            draw.text((0, y_pos), line, font=font, fill=(*color, 255))
        
        # Convert to OpenCV format and composite
        text_cv = cv2.cvtColor(np.array(text_img), cv2.COLOR_RGBA2BGRA)
        alpha = text_cv[:, :, 3] / 255.0
        
        # Calculate final position for vertical centering
        box_height = y_max - y_min
        composite_x = text_start_x
        composite_y = y_min + (box_height - text_height) // 2
        
        # Composite onto frame
        composite_text_on_frame(frame, text_cv, alpha, composite_x, composite_y)
        
    except Exception as e:
        print(f"[RENDER] Error rendering text '{text[:20]}...': {e}")
        # Fallback to OpenCV
        opencv_text_fallback(frame, lines[0] if lines else text, 
                           (text_start_x, y_min + (y_max - y_min) // 2), 
                           color, font_size)
    
    return frame

def create_inpainting_mask(frame, detections, text_mapping):
    """Create mask for inpainting original text"""
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    
    for det in detections:
        text = det.get("text", "").strip()
        if text in text_mapping:
            bbox = det.get("bbox")
            if bbox:
                try:
                    bbox_points = np.array(bbox)
                    x_min, y_min = bbox_points.min(axis=0).astype(int)
                    x_max, y_max = bbox_points.max(axis=0).astype(int)
                    cv2.rectangle(mask, (x_min, y_min), (x_max, y_max), 255, -1)
                except Exception as e:
                    print(f"[MASK] Error creating mask for '{text}': {e}")
    
    return mask

def process_video_segment(video_path, start_frame, end_frame, data, text_mapping, 
                         text_properties, output_file, fps, width, height):
    """Process a video segment with text replacement"""
    
    # Build detection lookup
    detection_dict = {item["frame"]: item.get("detections", []) 
                     for item in data.get("detections", [])}
    cached_frames = sorted(detection_dict.keys())
    
    # Setup video writer
    writer = cv2.VideoWriter(output_file, cv2.VideoWriter_fourcc(*'mp4v'), 
                           fps, (width, height))
    
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    
    total_frames = end_frame - start_frame + 1
    for frame_idx in range(start_frame, end_frame + 1):
        ret, frame = cap.read()
        if not ret:
            break
        
        # Progress logging every 100 frames
        current_frame = frame_idx - start_frame + 1
        if current_frame % 100 == 0:
            print(f"Processing frame {current_frame}/{total_frames}")
        
        # Find nearest detections
        nearest_frame = find_nearest_cached_frame(frame_idx, cached_frames)
        if nearest_frame is None:
            writer.write(frame)
            continue
        
        detections = detection_dict.get(nearest_frame, [])
        
        # Apply inpainting mask
        mask = create_inpainting_mask(frame, detections, text_mapping)
        if np.any(mask):
            frame = cv2.inpaint(frame, mask, 3, cv2.INPAINT_TELEA)
        
        # Render new text
        for det in detections:
            original_text = det.get("text", "").strip()
            if original_text in text_mapping:
                new_text = text_mapping[original_text].strip()
                if new_text and original_text in text_properties:
                    bbox = det.get("bbox")
                    if bbox:
                        frame = render_text(frame, new_text, bbox, text_properties[original_text])
        
        writer.write(frame)
    
    cap.release()
    writer.release()

def replace_text_in_video(json_path, frame_data, target_frame, text_mapping, output_video_filename=None):
    """Streamlined video text replacement function"""
    
    # Initialize font system
    init_font_system()
    
    # Load data
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    video_path = data.get("input_video")
    if not os.path.exists(video_path):
        raise ValueError(f"Input video not found: {video_path}")
    
    # Get video properties using ffprobe
    total_frames, duration = get_video_metadata(video_path)
    print(total_frames, duration)
    
    # Get video properties for writing
    cap = cv2.VideoCapture(video_path)
    fps = total_frames/duration
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    
    # Calculate time ranges
    slide_start_time = data.get("slide_start_time", 0)
    slide_end_time = min(data.get("slide_end_time", duration), duration)
    start_frame = int(slide_start_time * fps)
    end_frame = min(int(round(slide_end_time * fps)), total_frames - 1)
    print(f"[REPLACE] Processing frames {start_frame} to {end_frame} ({slide_start_time}s to {slide_end_time}s)")
    if not output_video_filename:
        base = os.path.splitext(os.path.basename(video_path))[0]
        output_video_filename = f"output/{base}_modified.mp4"
    
    print("[REPLACE] Analyzing text properties...")
    text_style_map = analyze_fonts_and_sizes(video_path, frame_data, target_frame)
    
    # Prepare text properties with font identification
    text_properties = {}
    for original_text, replacement_text in text_mapping.items():
        if original_text in text_style_map:
            style = text_style_map[original_text]
            
            # Identify font if possible
            font_name = identify_font_for_text(original_text, frame_data, target_frame, 
                                             video_path, width, height)
            
            text_properties[original_text] = {
                "color": style["color"],
                "font_size": style["font_size"],
                "font_name": font_name
            }
    
    # Process video
    print("[REPLACE] Processing video...")
    original_clip = VideoFileClip(video_path)
    
    # Create clips
    clips = []
    if slide_start_time > 0:
        clips.append(original_clip.subclip(0, slide_start_time))
    
    # Process middle segment
    temp_file = "temp_processed.mp4"
    process_video_segment(video_path, start_frame, end_frame, data, 
                         text_mapping, text_properties, temp_file, fps, width, height)
    clips.append(VideoFileClip(temp_file))
    
    if end_frame < total_frames - 1:
        clips.append(original_clip.subclip(slide_end_time, duration))
    
    # Combine and save
    final_clip = concatenate_videoclips(clips, method="compose")
    if original_clip.audio:
        final_clip = final_clip.set_audio(original_clip.audio)
    
    final_clip.write_videofile(output_video_filename, codec="libx264", 
                              preset="ultrafast", audio_codec="aac", threads=4)
    
    # Cleanup
    original_clip.close()
    for clip in clips:
        clip.close()
    if os.path.exists(temp_file):
        os.remove(temp_file)
    
    print(f"[REPLACE] Output saved to {output_video_filename}")
    return output_video_filename

# --- NLP layer ---

def generate_mapping(user_prompt, frame_text_data):    
    MODEL_NAME = "Qwen/Qwen2.5-3B-instruct"
    MODEL_CACHE = "./model_cache/qwen2.5-3B"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, cache_dir=MODEL_CACHE, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, 
        cache_dir=MODEL_CACHE, 
        trust_remote_code=True,
        torch_dtype=torch.float16 if device.type == 'cuda' else torch.float32,
        device_map={"": 0} if device.type == 'cuda' else None
    )

    system_prompt = system_prompt = system_prompt = f"""
    You are a precise text editing assistant for video slides. Your output MUST be a Python dictionary: {{"Original text": "New text"}} based on user instruction.

Context is a list of 'slide_elements':
- 'text': string on the slide
- 'bbox': [[x1, y1], [x2, y2], [x3, y3], [x4, y4]] (top-left is 0,0)

Rules:
1.  Edit ONLY text from the context. NEVER add new text.
2.  Infer text roles (title, etc.) from 'bbox' (size, position):
    -   Largest text (most characters) is often a heading.
    -   Topmost text (smallest y) is often a title.
    -   Text near the bottom is often a footer.
3.  If multiple texts match a role, apply changes to all.
4.  Translate all legible text when asked.
5.  Your output MUST be a Python dictionary with the format: {{"Original text": "New text"}}.
6.  If text should be removed, set it to an empty string "".
7.  Do NOT output any extra text or hallucinated information.

Examples:
- User: "Change the main title to 'Welcome'"
  → {{"Outline part 1": "Welcome"}} (IF "Outline part 1" is the largest/topmost)
- User: "Translate to Spanish"
  → {{"Outline part 1": "Esquema parte 1", "Introducing the lecturers": "Presentando a los profesores", ...}}
- User: "Replace the bottom text with 'End of Lecture'"
  → {{"Exam": "End of Lecture"}} (IF "Exam" is near the bottom)

Context:
{json.dumps(frame_text_data)}

User:
{user_prompt}
    """
    
    # Generate response
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]
    
    conversation = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt").to(device)
    
    with torch.no_grad():
        output_ids = model.generate(conversation, max_new_tokens=512, do_sample=False, pad_token_id=tokenizer.pad_token_id)
    
    response = tokenizer.decode(output_ids[0][conversation.shape[1]:], skip_special_tokens=True)
    
    # Parse JSON response with fallbacks
    try:
        # Try direct parsing
        return json.loads(response)
    except:
        print(response)
        return None



'''
    # System prompt with examples and rules
    system_prompt = system_prompt = system_prompt = f"""
You are a helpful assistant that converts natural language instructions into a dictionary of text edits for video slides.

Your output must be a valid Python dictionary in the form: {{"Original text": "New text"}} — mapping what text should be changed on the slide.

**Context format:**
A list of detections with:
- `text`: string on the slide
- `bbox`: bounding box as [[x1, y1], [x2, y2], [x3, y3], [x4, y4]]
- `confidence`: OCR confidence
Coordinates: (0,0) is top-left. x → right, y → down.

**Rules:**
- Attempt to fix misspellings or OCR errors when possible
- Only edit texts that appear in the context
- Translate all legible text when asked
- To remove text, set it to ""
- Largest = longest text string
- Title = topmost (smallest y)
- Subtitle = second from top
- Bottom = largest y
- If ambiguous (e.g., duplicate labels), apply to all matches
- No extra output or hallucinated text.

**Example context:**
{{
  "detections": [
    {{"text": "Outline part 1", "bbox": [[366,12],[610,12],[610,65],[366,65]]}},
    {{"text": "Introducing the lecturers", "bbox": [[412,136],[808,136],[808,192],[412,192]]}},
    {{"text": "Theory", "bbox": [[412,222],[535,222],[535,271],[412,271]]}},
    {{"text": "Labs", "bbox": [[417,305],[497,305],[497,341],[417,341]]}},
    {{"text": "Exam", "bbox": [[419,385],[509,385],[509,421],[419,421]]}}
  ]
}}

**Examples:**
- User: "Change 'Outline part 1' to 'Overview'"  
  → {{"Outline part 1": "Overview"}}

- User: "Replace all '2024' with '2025'"  
  → {{"2024": "2025"}}

- User: "Translate everything to French"  
  → {{"Outline part 1": "Plan partie 1", "Introducing the lecturers": "Présentation des conférenciers", "Theory": "Théorie", "Labs": "Laboratoires", "Exam": "Examen"}}

- User: "Change the largest text to 'Hello world'"  
  → {{"Introducing the lecturers": "Hello world"}}

- User: "Change the title to 'Welcome'"  
  → {{"Outline part 1": "Welcome"}}

- User: "Change the text at the bottom to 'End'"  
  → {{"Exam": "End"}}

- User: "Remove the subtitle"  
  → {{"Introducing the lecturers": ""}}

- User: "Add 'New:' before 'Labs'"  
  → {{"Labs": "New: Labs"}}

- User: "Update the year to 2025"  
  → {{"2024": "2025"}}

- User: "Change the 'Labs' at the bottom to 'Workshops'"  
  → {{"Labs": "Workshops"}}

**Use the same logic for the new context below.**  
Context:  
{json.dumps(frame_text_data)}
"""
'''