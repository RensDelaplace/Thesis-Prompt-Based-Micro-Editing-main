# Prompt-based Video Editing for Reusable E-learning Lectures

**Important Note:** This repository contains Python scripts and Jupyter notebooks developed during the research and exploration phase of a master's thesis. It is **not a polished software tool** but rather a collection of experimental code used to investigate various techniques in video manipulation, primarily focusing on speech and slide content editing. It also includes explorations into related areas like audio enhancement, summarization, and translation.

## About This Repository

This collection of code provides approaches and pipelines for:

* **Speech Manipulation:**
    * Transcribing spoken content in videos.
    * Editing the transcribed text.
    * Synthesizing new audio from modified text using different Text-to-Speech (TTS) engines.
    * Integrating the synthesized speech with the original.
    * Attempting to lip-sync the generated audio back to the original video.
* **Slide Content Editing:**
    * Detecting and extracting textual content from presentation slides within videos using OCR.
    * Modifying or translating this text, optionally using an NLP layer for this.
    * Re-rendering the video frames with the altered slide content.
* **Additional Explorations:**
    * Audio enhancement techniques.
    * Standalone transcription functionalities.
    * Text translation and summarization of transcribed content.

The code is primarily organized into Jupyter notebooks, which were used for iterative development, testing, and visualization of results.

## Repository Structure

The repository is organized as follows, reflecting its developmental nature:

```
.
├── input/                  # Video and audio files used for testing.
├── output/                 # Directory where processed output files are saved during experiments.
├── scripts/                # Contains Python scripts with core logic developed for various tasks.
│   ├── pipeline.py         # Orchestrates the end-to-end speech editing workflow.
│   ├── transcribe.py       # Handles video/audio transcription using WhisperX.
│   ├── edit_video.py       # Core logic for slide content detection (OCR) and text replacement in videos.
│   ├── video_edit_extras.py # Additional functions for video processing and OCR experimentation.
│   ├── edit_transcript.py  # Functions for processing and allowing manual editing of transcription files.
│   ├── tts.py              # Wrappers and functions for various Text-to-Speech engines.
│   ├── edit_audio.py       # Utilities for audio manipulation like cutting, pasting, blending, and format conversion.
│   ├── lipsync.py          # Functions to perform lip-synchronization, primarily using Wav2Lip.
│   ├── translate.py        # Scripts for translating transcribed text.
│   └── summarize.py        # Scripts for summarizing transcribed text.
├── intermediate/           # Stores intermediate results from processing pipelines, for debugging and analysis.
│   ├── transcripts/        # Intermediate transcription files (e.g., .srt, parsed_subtitles.txt).
│   ├── clips/              # Temporary audio clips extracted during speech editing experiments.
│   └── edited_clips/       # Modified audio clips after TTS processing trials.
├── model_cache/            # Directory for caching downloaded models (TTS, WhisperX, etc.).
├── speech_edit_pipeline.ipynb # Notebook exploring an end-to-end speech editing workflow.
├── slide_edit_pipeline.ipynb  # Notebook exploring an end-to-end slide content editing workflow.
├── transcription.ipynb     # Notebook focusing on experiments with video/audio transcription.
├── speech_editing.ipynb    # Notebook containing earlier tests of individual speech editing components.
├── lipsync.ipynb           # Notebook for testing and experimenting with lip-syncing methods.
├── requirements.txt        # Python package dependencies for the development environment.
└── README.md               # This file.

```

## Intermediate Files

During the experimental process, various intermediate files are generated within the `intermediate/` directory. These were crucial for debugging and understanding each step:

* `intermediate/transcripts/`:
    * `.srt` files: Subtitle files generated from video audio.
    * `parsed_subtitles.txt`: Parsed text from subtitles, used for further experimentation.
* `intermediate/clips/`:
    * `clip_*.wav`: Audio segments extracted from original recordings.
* `intermediate/edited_clips/`:
    * `edited_clip_*.wav`: Audio segments synthesized by TTS engines.
* **(Slide Editing) `output/` or a specified path:**
    * `frame_data.json`: JSON output from OCR and frame analysis, detailing detected text and locations.
    * `annotated_video.mp4`: Debugging videos with visual annotations (e.g., bounding boxes).


## Setup and Installation (Replicating the Environment)

If you wish to attempt to run this experimental code:

0. **Ensure docker is installed**
    if docker is not installed, go to `https://docs.docker.com/desktop/setup/install/windows-install/` to install it.

1.  **Clone the repository:**
    ```bash
    git clone https://github.ugent.be/redlapla/Lecturedit.git
    cd Lecturedit/
    ```

2.  **Create a virtual environment:**
    ```bash
    python3 -m venv venv

    # Activate it:
    # On Linux/macOS
    source venv/bin/activate
    # On Windows
    venv\Scripts\activate
    ```

3.  **Install Python packages:**


    First, **Install the appropriate PyTorch version for your CUDA driver.** Check your CUDA version using the `nvidia-smi` command.
    Then, visit the official PyTorch installation guide: [https://pytorch.org/get-started/locally/](https://pytorch.org/get-started/locally/)

    > **Note:** This demo was developed and tested with **CUDA 12.4**.

    When torch is installed, **install all other requirements**:

    ```bash
    pip install -r requirements.txt
    ```
    * **Note:** This `requirements.txt` reflects the environment at the time of development. Compatibility with newer library versions is not guaranteed.

4. **Download Models and Images**

    Run the `setup.py` script to download model weights and Docker images.

    * Not all model weights will be downloaded automatically due to limitations with hosting everything on a personal Hugging Face repository. Most will be installed successfully, while others will be downloaded automatically the first time the corresponding model is used.
    * If you do not plan to test all models, you can edit `setup.py` to exclude the ones you do not need. This can help reduce storage usage.
    * If these resources are not already installed when a function needs them, they will be downloaded at runtime. This can cause **delays**, so mostly installing them in advance with the setup script is recommended.
    * The `model_cache/` directory is used to store downloaded models and related files.


5.  **Prepare input files:**
    * Place your own test video/audio files in `input/` or modify paths in the notebooks.

## Navigating the Code (Usage Notes)

* The Jupyter notebooks (`.ipynb` files) are the primary entry points for understanding the different experimental workflows.
* **`speech_edit_pipeline.ipynb`** and **`slide_edit_pipeline.ipynb`** demonstrate the more complete pipelines.
* Other notebooks (`transcription.ipynb`, `speech_editing.ipynb`, `lipsync.ipynb`) focus on specific components or earlier tests.
* **Expect to adapt paths and parameters.** This code was developed in a specific environment and for particular test files.


## Important Considerations

* **Experimental:** This code is a part of the exploration and development phase of an academic work. It may contain bugs and lacks full error handling.
* **File Paths:** Many paths are hardcoded and may need adjustment.
* **Hardware:** GPU acceleration (NVIDIA CUDA) is recommended for heavy tasks like TTS and lip-syncing. CPU-only performance will be slower.
* **Storage:** Full testing requires 60 GB of disk space because of large models and Docker images.
* **Docker:** Docker is needed to run isolated models that cannot run together in one environment.
