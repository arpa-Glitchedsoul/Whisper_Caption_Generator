# Whisper Caption Generator

A desktop GUI application that uses OpenAI Whisper to generate subtitle captions from videos.

## Features

- Video drag-and-drop support
- Whisper-based transcription
- CUDA / CPU support
- FP32 / FP16 / BF16 options
- Single-line and double-line captions
- Maximum character control
- Minimum caption duration
- Caption gap control
- Caption preview before saving
- Fast regeneration using cached transcription
- Safe SRT saving with Replace / Create New / Cancel
- Automatic numbered copies for duplicate filenames

## Requirements

- Python 3.12
- FFmpeg
- NVIDIA GPU with CUDA support for GPU acceleration (optional)

## Installation

### 1. Clone the repository
    2. Install Python dependencies
        pip install -r requirements.txt
    3. Install PyTorch

        Install the appropriate PyTorch build for your system.

        For NVIDIA CUDA systems, use the official PyTorch installation instructions.

    4. Install FFmpeg

        FFmpeg and FFprobe must be installed and available in your system PATH.

    5.  Usage

            Run:

                python gui.py

            Then:

                Select or drag a video into the application.
                Choose the caption settings.
                Click Generate Preview.
                Review the generated captions.
                Change settings and regenerate if necessary.
                Click Save SRT.
                If the output file already exists, choose Replace, Create New, or Cancel.
    6. Caption Settings
        Setting       	        Description
        Model	                Whisper model used for transcription
        Device	                Automatic, CUDA, or CPU
        Precision	            FP32, FP16, or BF16
        Max Characters	        Maximum characters allowed per caption line
        Minimum Duration	    Minimum caption duration
        Gap	                    Gap between captions in frames
        Lines	                Single-line or double-line captions
    7. Project Structure
        Whispr_Caption_Generator/
        ├── gui.py
        ├── whisper_caption_generator.py
        ├── requirements.txt
        ├── .gitignore
        └── README.md
    8. Notes

        Whisper model files are downloaded and cached locally. Generated SRT files are not tracked by Git.

        GPU acceleration requires a compatible NVIDIA CUDA environment.

    9. License

        This project uses OpenAI Whisper, which is licensed under the MIT License.


git clone <your-repository-url>
cd Whispr_Caption_Generator