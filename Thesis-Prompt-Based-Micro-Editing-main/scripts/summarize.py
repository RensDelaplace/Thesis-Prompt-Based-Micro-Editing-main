import os
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

def load_model():
    model_name = "facebook/bart-large-cnn"  # Using BART for summarization
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    return tokenizer, model

def summarize_text(text, tokenizer, model):
    input_ids = tokenizer.encode(text, return_tensors="pt", max_length=1024, truncation=True)
    
    with torch.no_grad():
        output_ids = model.generate(input_ids, max_length=200, min_length=50, length_penalty=2.0, num_beams=5)
    
    summary = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    return summary

def summarize_subtitles(file_path):
    tokenizer, model = load_model()
    print(f"Starting summarization of file: {file_path}")
    output_file = f"{os.path.splitext(file_path)[0]}_summary.txt"
    
    with open(file_path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    
    print("File read successfully")
    
    # Extract all text lines
    full_text = " ".join([line.strip().replace("Text: ", "") for line in lines if line.startswith("Text: ")])
    
    # Generate summary
    summary = summarize_text(full_text, tokenizer, model)
    
    # Save summary to a new file
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(summary)
    
    print(f"Summary saved as: {output_file}")