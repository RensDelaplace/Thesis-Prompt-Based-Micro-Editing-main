def process_video(input_video, output_video, ocr_update_fps=1, save_results=True, detect_slides=True, similarity_threshold=0.7):
    """
    Process a video with OCR and optionally detect slide changes.
    
    Args:
        input_video: Path to input video file
        output_video: Path to save annotated video
        ocr_update_fps: How many times per second to perform OCR
        save_results: Whether to save OCR results to JSON file
        detect_slides: Whether to detect slide changes
        similarity_threshold: Threshold for slide change detection (0-1)
    
    Returns:
        Slide changes if detect_slides=True, otherwise OCR results
    """
    # Initialize the OCR reader
    reader = easyocr.Reader(['en'], gpu=True)
    
    # Open the video
    cap = cv2.VideoCapture(input_video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Set up video writer
    out = cv2.VideoWriter(output_video, cv2.VideoWriter_fourcc(*'XVID'), fps, (width, height))
    
    # Calculate how many frames to skip between OCR operations
    frame_skip = max(1, int(fps / ocr_update_fps))
    
    frame_count = 0
    last_results = []
    all_frame_results = []
    slide_changes = []
    previous_text = ""
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # Perform OCR at regular intervals
        if frame_count % frame_skip == 0:
            current_time = frame_count / fps  # Current time in seconds
            last_results = reader.readtext(frame)
            
            if detect_slides or save_results:
                frame_data = {
                    "frame_number": frame_count,
                    "timestamp": current_time,
                    "text_results": [{"text": text, "confidence": prob} for (bbox, text, prob) in last_results]
                }
                
                # Add to all results if saving
                if save_results:
                    all_frame_results.append(frame_data)
                
                # Check for slide change if detecting
                if detect_slides:
                    # Get combined text from current frame
                    current_text = " ".join([item["text"] for item in frame_data["text_results"]])
                    
                    # First frame is always a slide
                    if frame_count == 0 or not previous_text:
                        slide_changes.append({
                            "frame": frame_count,
                            "timestamp": current_time,
                            "text": current_text
                        })
                    else:
                        # Only calculate similarity if we have text
                        if current_text.strip():
                            similarity = SequenceMatcher(None, previous_text, current_text).ratio()
                            
                            # If similarity is below threshold, we have a new slide
                            if similarity < similarity_threshold:
                                slide_changes.append({
                                    "frame": frame_count,
                                    "timestamp": current_time,
                                    "text": current_text,
                                    "similarity": similarity
                                })
                    
                    # Update previous text for next comparison
                    if current_text.strip():
                        previous_text = current_text
            
        # Annotate the current frame with the latest OCR results
        for (bbox, text, prob) in last_results:
            # Convert coordinates to integers
            top_left = tuple(map(int, bbox[0]))
            bottom_right = tuple(map(int, bbox[2]))
            
            # Draw rectangle and text
            cv2.rectangle(frame, top_left, bottom_right, (0, 255, 0), 2)
            cv2.putText(frame, text, (top_left[0], top_left[1] - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
        
        # Write the annotated frame
        out.write(frame)
        frame_count += 1
    
    # Release resources
    cap.release()
    out.release()
    print(f"Processed video saved as: {output_video}")
    
    # Save OCR results to a file
    if save_results and all_frame_results:
        results_file = f"{output_video.split('.')[0]}_ocr_results.json"
        with open(results_file, 'w') as f:
            json.dump(all_frame_results, f, indent=2)
        print(f"OCR results saved to: {results_file}")
    
    # Save slide changes to a file
    if detect_slides and slide_changes:
        slides_file = f"{output_video.split('.')[0]}_slide_changes.json"
        with open(slides_file, 'w') as f:
            json.dump(slide_changes, f, indent=2)
        print(f"Detected {len(slide_changes)} slide changes, saved to: {slides_file}")
    
    # Return appropriate results
    if detect_slides:
        return slide_changes
    else:
        return all_frame_results if save_results else None

# Was used during development
def detect_slide_changes_from_file(ocr_results_file, similarity_threshold=0.7):
    """
    Detect slide changes from a previously saved OCR results file.
    
    Args:
        ocr_results_file: Path to JSON file with OCR results
        similarity_threshold: Threshold for text similarity (0-1)
    
    Returns:
        List of dictionaries with slide change timestamps
    """
    # Load OCR results
    with open(ocr_results_file, 'r') as f:
        ocr_results = json.load(f)
    
    slide_changes = []
    previous_text = ""
    
    # Process each frame
    for frame_data in ocr_results:
        # Get combined text
        current_text = " ".join([item["text"] for item in frame_data["text_results"]])
        
        # First frame is always a slide
        if not slide_changes:
            slide_changes.append({
                "frame": frame_data["frame_number"],
                "timestamp": frame_data["timestamp"],
                "text": current_text
            })
        elif current_text.strip():  # Skip empty text results
            similarity = SequenceMatcher(None, previous_text, current_text).ratio()
            
            # If similarity is below threshold, we have a new slide
            if similarity < similarity_threshold:
                slide_changes.append({
                    "frame": frame_data["frame_number"],
                    "timestamp": frame_data["timestamp"],
                    "text": current_text,
                    "similarity": similarity
                })
        
        # Update previous text for next comparison
        if current_text.strip():
            previous_text = current_text
    
    # Save slide changes to a file
    base_name = ocr_results_file.split('_ocr_results.json')[0]
    slides_file = f"{base_name}_slide_changes.json"
    with open(slides_file, 'w') as f:
        json.dump(slide_changes, f, indent=2)
    print(f"Detected {len(slide_changes)} slide changes, saved to: {slides_file}")
    
    return slide_changes

def perform_ocr_and_annotate(image_path, output_path='annotated_output.png', gpu=True):

    reader = easyocr.Reader(['en'], gpu=gpu)
    image = cv2.imread(image_path)
    results = reader.readtext(image_path)

    # Draw boxes
    for (bbox, text, confidence) in results:
        (tl, tr, br, bl) = bbox
        tl = tuple(map(int, tl))
        br = tuple(map(int, br))
        cv2.rectangle(image, tl, br, (0, 255, 0), 2)
        # Write text
        cv2.putText(image, text, (tl[0], tl[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)

    for res in results:
        print(f"Text: {res[1]}, Confidence: {res[2]:.2f}")

    # Svae annotated image
    cv2.imwrite(output_path, image)
    # Plot
    plt.figure(figsize=(10, 10))
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.title("OCR Resultaat met Annotatie")
    plt.axis("off")
    plt.show()


# EXTRA, was used during development, no longer needed
def get_available_system_fonts():
    """Returns a list of system fonts that PIL can use."""
    fonts = []
    if platform.system() == "Windows":
        font_dir = "C:\\Windows\\Fonts"
        for font in os.listdir(font_dir):
            if font.lower().endswith('.ttf'):
                fonts.append(os.path.join(font_dir, font))
    elif platform.system() == "Darwin":
        font_dir = "/Library/Fonts"
        for font in os.listdir(font_dir):
            if font.lower().endswith('.ttf'):
                fonts.append(os.path.join(font_dir, font))
    elif platform.system() == "Linux":
        font_dirs = ["/usr/share/fonts", "/usr/local/share/fonts", "~/.fonts"]
        for font_dir in font_dirs:
            real_dir = os.path.expanduser(font_dir)
            if os.path.exists(real_dir):
                for font in os.listdir(real_dir):
                    if font.lower().endswith('.ttf'):
                        fonts.append(os.path.join(real_dir, font))
    print(f"[INFO] Found {len(fonts)} system fonts.")
    return fonts