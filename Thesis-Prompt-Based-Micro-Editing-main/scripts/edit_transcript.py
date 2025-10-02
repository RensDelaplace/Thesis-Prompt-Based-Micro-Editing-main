import re
import shutil
import difflib
from pathlib import Path

def process_transcription(audio_path: Path, srt_path: Path, transcript_dir: Path):
    """Handle initial audio processing and transcript generation"""
    
    # Generate cleaned transcripts
    subtitles = parse_srt(srt_path)
    
    # Write transcript files using parameter
    parsed_subtitles = transcript_dir / "parsed_subtitles.txt"
    clean_transcript = transcript_dir / "clean_transcript.txt"
    adjusted_transcript = transcript_dir / "adjusted_transcript.txt"
    
    write_parsed_subtitles(subtitles, parsed_subtitles)
    write_clean_transcript(subtitles, clean_transcript)
    create_adjusted_transcript(clean_transcript, adjusted_transcript)
    
    print("Edit the adjusted transcript:", adjusted_transcript)
    input("Press Enter to continue after editing...")
    
    # Process the edited transcript
    edited_timestamps = compare_transcripts_and_get_timestamps(
        subtitles, 
        clean_transcript,
        adjusted_transcript
    )
    
    # Return both subtitles and edited segments for external use
    return subtitles, [e for e in edited_timestamps if e["type"] == "edited"]

def parse_srt(file_path):
    """
    Parses an .srt file and extracts sentences with their start and end timestamps.
    
    - Uses the first marked word as the sentence start time.
    - Ends a sentence at '.', '!', or '?', unless the '.' is part of an abbreviation.
    - Ensures sentences are unique and complete.
    
    Args:
        file_path (str): Path to the .srt file.
    
    Returns:
        list: A list of dictionaries, each containing:
              - 'text': The sentence.
              - 'start_time': The start timestamp.
              - 'end_time': The end timestamp.
    """
    with open(file_path, 'r', encoding='utf-8') as file:
        content = file.read()
    
    blocks = re.split(r'\n\s*\n', content.strip())  # Split into blocks
    sentences = []
    current_sentence = []
    start_time = None
    first_word_found = False  # Track if the first word of a sentence is found

    # Define common abbreviations that don't end a sentence
    abbreviations = {"i.e.", "e.g.", "etc.", "Mr.", "Mrs.", "Ms.", "Dr.", "Prof.", "Inc.", "Corp.", "Ltd."}

    for block in blocks:
        lines = block.splitlines()
        if len(lines) < 3:
            continue  # Skip invalid blocks

        timestamp_line = lines[1]
        start_ts, end_ts = timestamp_line.split(' --> ')
        text = ' '.join(lines[2:])  # Join subtitle lines
        marked_words = re.findall(r'<u>(.*?)</u>', text)  # Extract marked words

        if not marked_words:
            continue  # Skip blocks without <u> tags

        for word in marked_words:
            if not first_word_found:
                # First marked word in a new sentence
                start_time = start_ts
                first_word_found = True
            
            current_sentence.append(word)

            # Check if the word ends with '.', '!', or '?' and handle abbreviations
            if re.search(r'[.!?]$', word):
                if not (word.endswith('.') and word in abbreviations):
                    # End of a sentence
                    sentence_text = " ".join(current_sentence)
                    sentences.append({
                        'text': sentence_text,
                        'start_time': start_time,
                        'end_time': end_ts
                    })
                    current_sentence = []  # Reset sentence buffer
                    first_word_found = False  # Reset for next sentence

    return sentences

def write_parsed_subtitles(subtitles, output_file):
    """
    Writes parsed subtitles to a file.

    Args:
        subtitles (list): List of parsed subtitle dictionaries.
        output_file (str): Output file path.
    """
    with open(output_file, 'w', encoding='utf-8') as file:
        for sub in subtitles:
            file.write(f"Text: {sub['text']}\n")
            file.write(f"Start Time: {sub['start_time']}\n")
            file.write(f"End Time: {sub['end_time']}\n")
            file.write("-" * 40 + "\n")

def write_clean_transcript(subtitles, output_file):
    """
    Writes each sentence from parsed subtitles to a clean transcript file with one sentence per line.

    Args:
        subtitles (list): List of parsed subtitle dictionaries.
        output_file (str): Output file path.
    """
    with open(output_file, 'w', encoding='utf-8') as file:
        for sub in subtitles:
            file.write(f"{sub['text']}\n")  # Write sentence on a new line

def create_adjusted_transcript(clean_file, adjusted_file):
    shutil.copyfile(clean_file, adjusted_file)
    print(f"Adjusted transcript created as: {adjusted_file}")

def compare_transcripts_and_get_timestamps(subtitles, clean_file, adjusted_file):
    # Read clean and adjusted transcripts
    with open(clean_file, 'r', encoding='utf-8') as file:
        clean_sentences = [line.strip() for line in file.readlines() if line.strip()]
    
    with open(adjusted_file, 'r', encoding='utf-8') as file:
        adjusted_sentences = [line.strip() for line in file.readlines() if line.strip()]
    
    # Use difflib to find differences
    differ = difflib.SequenceMatcher(None, clean_sentences, adjusted_sentences)
    
    edited_timestamps = []
    
    for opcode in differ.get_opcodes():
        tag, clean_start, clean_end, adjusted_start, adjusted_end = opcode
        
        if tag == 'replace':
            # Check if the number of sentences replaced matches
            if clean_end - clean_start == adjusted_end - adjusted_start:
                # Pair each original sentence with the adjusted one
                for i in range(clean_start, clean_end):
                    original_text = clean_sentences[i]
                    adjusted_text = adjusted_sentences[adjusted_start + (i - clean_start)]
                    # Use index to get timestamps directly from subtitles
                    start_time = subtitles[i]['start_time']
                    end_time = subtitles[i]['end_time']
                    edited_timestamps.append({
                        'start_time': start_time,
                        'end_time': end_time,
                        'original_text': original_text,
                        'adjusted_text': adjusted_text,
                        'type': 'edited'
                    })
            else:
                print(f"Warning: Replacement at indices {clean_start}-{clean_end} has "
                      f"{clean_end - clean_start} original sentences and "
                      f"{adjusted_end - adjusted_start} adjusted sentences. Skipping.")
        
        elif tag == 'delete':
            for i in range(clean_start, clean_end):
                original_text = clean_sentences[i]
                # Use index for deleted sentences
                start_time = subtitles[i]['start_time']
                end_time = subtitles[i]['end_time']
                edited_timestamps.append({
                    'start_time': start_time,
                    'end_time': end_time,
                    'original_text': original_text,
                    'adjusted_text': None,
                    'type': 'deleted'
                })
        
        elif tag == 'insert':
            for i in range(adjusted_start, adjusted_end):
                adjusted_text = adjusted_sentences[i]
                # No direct subtitle; could infer from context, but skip timestamps for now
                edited_timestamps.append({
                    'start_time': None,
                    'end_time': None,
                    'original_text': None,
                    'adjusted_text': adjusted_text,
                    'type': 'added'
                })
    
    return edited_timestamps