# Whisper Caption Generator

A desktop GUI application that uses OpenAI Whisper to generate subtitle captions from videos.

The application provides control over transcription hardware, precision, caption formatting, timing, and output handling, with a preview workflow that allows captions to be regenerated without repeating the transcription when the source transcription is already cached.

## Features

- Video file selection
- Drag-and-drop video support
- OpenAI Whisper-based transcription
- CUDA GPU acceleration
- CPU processing
- FP32, FP16, and BF16 precision options
- Whisper `small` and `medium` models
- Single-line and double-line captions
- Maximum character control
- Minimum caption duration
- Caption gap control
- Caption preview before saving
- Cached transcription for faster caption regeneration
- Safe SRT file handling
- Replace / Create New / Cancel options for existing files
- Automatic numbered copies for duplicate filenames

## Screenshot

![Whisper Caption Generator](Screenshots/gui.png)

## How It Works

The application follows a simple workflow:

1. Select or drag a video into the application.
2. Select the Whisper model and processing settings.
3. Generate a transcription.
4. Convert the transcription into captions according to the selected formatting and timing settings.
5. Preview the generated captions.
6. Adjust the caption settings and regenerate if necessary.
7. Save the final captions as an SRT file.

The transcription is cached during the session, allowing caption formatting settings to be changed without repeatedly running Whisper on the same video.

## Requirements

- Python 3.12
- FFmpeg
- FFprobe
- NVIDIA GPU with a compatible CUDA environment for GPU acceleration (optional)

CPU processing is supported without an NVIDIA GPU.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/arpa-Glitchedsoul/Whisper_Caption_Generator.git
cd Whisper_Caption_Generator
```

### 2. Install Python dependencies

```bash
pip install -r requirements.txt
```

The project currently uses:

```text
openai-whisper==20250625
PySide6==6.11.1
```

### 3. Install PyTorch

PyTorch is required by OpenAI Whisper.

Install the appropriate PyTorch build for your system.

For NVIDIA CUDA systems, follow the official PyTorch installation instructions and select the CUDA version compatible with your system.

### 4. Install FFmpeg

FFmpeg and FFprobe must be installed and available through your system `PATH`.

You can verify the installation with:

```bash
ffmpeg -version
ffprobe -version
```

If both commands return version information, FFmpeg is available to the application.

## Usage

Start the application with:

```bash
python gui.py
```

Then:

1. Select a video or drag and drop one into the application.
2. Choose the Whisper model.
3. Select the processing device.
4. Select the desired precision.
5. Configure the caption formatting and timing settings.
6. Click **Generate Preview**.
7. Review the generated captions.
8. Change the settings and regenerate if necessary.
9. Click **Save SRT** to export the subtitles.

## Caption Settings

| Setting | Description |
|---|---|
| Model | Whisper model used for transcription. Currently supports `small` and `medium`. |
| Device | Selects how Whisper is processed: Automatic, CUDA, or CPU. |
| Precision | Selects FP32, FP16, or BF16 processing where supported. |
| Max Characters | Maximum number of characters allowed per caption line. |
| Minimum Duration | Minimum duration for each generated caption. |
| Gap | Minimum gap between captions, measured in frames. |
| Lines | Controls whether captions use a single line or two lines. |

## GPU Acceleration

The application supports NVIDIA CUDA acceleration when a compatible NVIDIA GPU, CUDA-enabled PyTorch installation, and appropriate drivers are available.

GPU acceleration can significantly reduce transcription time compared with CPU processing.

If CUDA is unavailable or CPU processing is selected, Whisper can run using the CPU instead.

## Precision Options

The application provides three precision options:

- **FP32** — Highest numerical precision and broad compatibility, but generally uses more memory.
- **FP16** — Uses reduced precision and can provide faster GPU processing with lower memory usage on supported hardware.
- **BF16** — Reduced precision format available on supported hardware.

The available performance and compatibility of each option depend on the selected device and hardware.

## Caption Regeneration

Caption generation is separated from transcription.

After a video has been transcribed, the transcription is cached so that caption settings can be changed without running Whisper again.

For example, you can:

1. Generate captions with a 40-character limit.
2. Preview the result.
3. Change the limit to 32 characters.
4. Generate the preview again.

The cached transcription can be reused instead of retranscribing the entire video.

This makes experimenting with caption formatting significantly faster.

## SRT Output Handling

When saving subtitles, the application checks whether a file with the same name already exists.

The user can choose:

- **Replace** — Replace the existing SRT file.
- **Create New** — Automatically create a numbered copy.
- **Cancel** — Cancel the save operation.

This prevents accidental overwriting of previously generated subtitle files.

## Project Structure

```text
Whisper_Caption_Generator/
│
├── gui.py
├── whisper_caption_generator.py
├── requirements.txt
├── .gitignore
└── README.md
```

### `gui.py`

Contains the graphical user interface and user interaction logic.

### `whisper_caption_generator.py`

Contains the core transcription and caption-generation functionality.

### `requirements.txt`

Contains the Python dependencies required by the project.

### `.gitignore`

Specifies files and directories that should not be tracked by Git.

### `README.md`

Project documentation and setup instructions.

## Model Downloads and Cache

Whisper model files are downloaded automatically when a model is used for the first time.

The downloaded models are cached locally by Whisper and can be reused for future runs without downloading them again.

Model storage location depends on the operating system and Whisper's local cache configuration.

## Generated Files

Generated SRT subtitle files are not intended to be tracked in the Git repository.

The project's `.gitignore` should be used to prevent generated output and other local files from being accidentally committed.

## Troubleshooting

### FFmpeg is not found

Make sure FFmpeg and FFprobe are installed and available in the system `PATH`.

Test them with:

```bash
ffmpeg -version
ffprobe -version
```

### CUDA is unavailable

Check that:

- An NVIDIA GPU is installed.
- NVIDIA drivers are installed.
- A CUDA-compatible PyTorch build is installed.
- The installed PyTorch version supports the required CUDA environment.

The application can still be used with CPU processing.

### Out of GPU memory

Larger Whisper models require more GPU memory.

If the selected model does not fit in available VRAM, try:

- Using the `small` model instead of `medium`.
- Using CPU processing.
- Using a lower-memory precision option where supported.

## License

This project uses [OpenAI Whisper](https://github.com/openai/whisper), which is licensed under the MIT License.

The project itself is provided under the license specified in this repository.

## Author

**Arpan Pal**

GitHub: [arpa-Glitchedsoul](https://github.com/arpa-Glitchedsoul)
