import os
import re
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# --- Helper functions ---
def load_model():
    model_name = "Helsinki-NLP/opus-mt-en-nl"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    return tokenizer, model

def translate_text(sentence, tokenizer, model):
    input_ids = tokenizer.encode(sentence, return_tensors="pt")
    with torch.no_grad():
        output_ids = model.generate(input_ids, max_length=200, num_beams=5, temperature=0.7, top_p=0.9)
    translated_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    return translated_text

# --- Main function ---
# Translates the parsed subtitles one sentence at a time
def translate_subtitles(file_path):
    tokenizer, model = load_model()
    print(f"Starting translation of file: {file_path}")
    output_file = f"{os.path.splitext(file_path)[0]}_nl.txt"
    
    with open(file_path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    
    print("File read successfully")
    
    translated_lines = []
    text_pattern = re.compile(r"^Text: (.*)")
    
    for line in lines:
        match = text_pattern.match(line)
        if match:
            original_text = match.group(1)
            translated_text = translate_text(original_text, tokenizer, model)
            translated_lines.append(f"Text: {translated_text}\n")
        else:
            translated_lines.append(line)
    
    with open(output_file, "w", encoding="utf-8") as f:
        f.writelines(translated_lines)
    
    print(f"Translated file saved as: {output_file}")