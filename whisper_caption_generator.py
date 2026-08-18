import os
import subprocess
import warnings
import torch
import whisper


FORBIDDEN_ENDINGS = {
    "i", "a", "an", "the",
    "to", "of", "and", "or", "but",
    "because", "with", "for",
    "in", "on", "at", "from",
    "is", "are", "was", "were",
    "am", "my", "your", "our",
    "this", "that",
}

_MODEL_CACHE = {}
_FPS_CACHE = {}

def clear_model_cache():
    """Release all cached Whisper models from memory."""

    global _MODEL_CACHE

    _MODEL_CACHE.clear()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def get_whisper_model(model_size, device, precision):
    """Load and reuse a Whisper model for the selected configuration."""

    cache_key = (model_size, device, precision)

    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    model = whisper.load_model(
        model_size,
        device=device
    )

    if precision == "bf16":
        model = model.to(dtype=torch.bfloat16)

    _MODEL_CACHE[cache_key] = model

    return model
def transcribe_video(
    video_path,
    model_size="small",
    device="auto",
    precision="fp32",
    progress_callback=None,
):
    """Load Whisper and transcribe the video with the selected device/precision."""

    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")

    # Resolve device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was selected, but CUDA is not available.")

    # Validate precision
    if precision == "fp16" and device != "cuda":
        raise RuntimeError("FP16 is only available with CUDA.")

    if precision == "bf16":
        if device == "cuda":
            if not torch.cuda.is_bf16_supported():
                raise RuntimeError(
                    "BF16 is not supported by this GPU."
                )

    if progress_callback:
        progress_callback("Loading Whisper model...", 5)

    model = get_whisper_model(
        model_size,
        device,
        precision
    )

    if progress_callback:
        progress_callback("Transcribing audio...", 15)

    try:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="Failed to launch Triton kernels.*"
            )

            result = model.transcribe(
                video_path,
                word_timestamps=True,
                fp16=(precision == "fp16"),
                verbose=None,
            )

    except Exception as error:
        message = str(error)

        if "nan" in message.lower():
            raise RuntimeError(
                "Whisper produced NaN values with the selected "
                "device/precision combination. Try FP32 or another "
                "supported configuration."
            ) from None

        raise RuntimeError(
            f"Whisper transcription failed:\n{error}"
        ) from None

    # Send detected language to the GUI
    if progress_callback:
        language = result.get("language", "unknown")
        progress_callback(
            f"Language detected: {language}",
            60
        )

    return result
def clean_length(text):
    """Count only letters and digits."""

    return sum(character.isalnum() for character in text)


def get_all_words(result):
    """Merge Whisper's word timestamps into one continuous word list."""

    words = []

    for segment in result["segments"]:
        words.extend(segment.get("words", []))

    return words


def get_video_fps(video_path):
    """Get and cache the video's FPS using FFprobe."""

    if video_path in _FPS_CACHE:
        return _FPS_CACHE[video_path]

    command = [
        "ffprobe",
        "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=r_frame_rate",
        "-of", "default=noprint_wrappers=1:nokey=1",
        video_path,
    ]

    try:
        output = subprocess.check_output(
            command,
            text=True,
            stderr=subprocess.PIPE,
        ).strip()
    except FileNotFoundError:
        raise RuntimeError(
            "ffprobe was not found. Please make sure FFmpeg is "
            "installed and available on your system PATH."
        ) from None
    except subprocess.CalledProcessError as error:
        raise RuntimeError(
            f"ffprobe failed to read video info for "
            f"'{os.path.basename(video_path)}':\n{error.stderr}"
        ) from None

    if not output or "/" not in output:
        raise RuntimeError(
            f"Could not determine frame rate for "
            f"'{os.path.basename(video_path)}'. The file may be "
            f"corrupt or have no video stream."
        )

    numerator, denominator = output.split("/")

    try:
        fps = float(numerator) / float(denominator)
    except (ValueError, ZeroDivisionError):
        raise RuntimeError(
            f"Invalid frame rate reported for "
            f"'{os.path.basename(video_path)}'."
        ) from None

    _FPS_CACHE[video_path] = fps

    return fps


def split_words_into_lines(words, max_chars, lines_per_caption=1):
    """
    Group Whisper words into natural caption lines.

    Uses precomputed character counts to reduce repeated work
    during caption optimization.
    """

    # Precompute cleaned word text once.
    word_texts = [
        word["word"].strip()
        for word in words
    ]

    # Precompute each word's clean character count.
    word_lengths = [
        clean_length(text)
        for text in word_texts
    ]

    def word_text(index):
        return word_texts[index]

    # Prefix sums let us calculate the character count of any
    # word range in O(1) instead of rebuilding the whole string.
    prefix_lengths = [0]

    for length in word_lengths:
        prefix_lengths.append(prefix_lengths[-1] + length)

    def clean_count(start, end):
        return prefix_lengths[end] - prefix_lengths[start]

    def get_text(start, end):
        return " ".join(
            word_text(i)
            for i in range(start, end)
        )

    def valid_ending(end):
        """Reject captions ending on a forbidden connector word."""

        last_word = word_text(end - 1).lower()
        last_word = last_word.rstrip(".,!?;:")

        return last_word not in FORBIDDEN_ENDINGS

    def score(start, end):
        """Lower score means a better caption break."""

        count = clean_count(start, end)
        unused = max_chars - count

        result = unused * 0.5
        text = get_text(start, end)

        if text.endswith((".", "?", "!")):
            result -= 25

        elif text.endswith((",", ";", ":")):
            result -= 8

        # Check punctuation inside the candidate without
        # rebuilding the candidate text repeatedly.
        for i in range(start, end - 1):
            if word_text(i).endswith((".", "?", "!")):
                result += 20

        if count < max_chars * 0.35:
            result += 18

        return result

    # =========================================================
    # SINGLE LINE
    # =========================================================

    if lines_per_caption == 1:

        word_count = len(words)

        dp = [float("inf")] * (word_count + 1)
        choice = [None] * (word_count + 1)

        dp[word_count] = 0

        for start in range(word_count - 1, -1, -1):

            for end in range(start + 1, word_count + 1):

                if clean_count(start, end) > max_chars:
                    break

                if not valid_ending(end):
                    continue

                current_score = score(start, end)

                if end < word_count:
                    if word_lengths[end] <= 2:
                        current_score += 20

                total_score = current_score + dp[end]

                if total_score < dp[start]:
                    dp[start] = total_score
                    choice[start] = end

        captions = []
        start = 0

        while start < word_count:

            end = choice[start]

            if end is None:
                end = start + 1

            captions.append(words[start:end])
            start = end

        return captions

    # =========================================================
    # DOUBLE LINE
    # =========================================================

    captions = []
    start = 0
    word_count = len(words)

    while start < word_count:

        best = None
        best_score = float("inf")

        for end in range(start + 1, word_count + 1):

            if clean_count(start, end) > max_chars * 2:
                break

            for split in range(start + 1, end):

                line1_length = clean_count(start, split)
                line2_length = clean_count(split, end)

                # line1_length only grows as split increases, so once
                # it exceeds max_chars every later split will too.
                if line1_length > max_chars:
                    break

                if line2_length > max_chars:
                    continue

                if not valid_ending(split):
                    continue

                if not valid_ending(end):
                    continue

                if line1_length < 4 or line2_length < 4:
                    continue

                balance = abs(line1_length - line2_length)

                candidate_score = (
                    balance
                    + score(start, split)
                    + score(split, end)
                )

                if candidate_score < best_score:
                    best_score = candidate_score
                    best = (
                        words[start:split],
                        words[split:end],
                    )

        if best is None:

            line = []
            index = start

            while index < word_count:

                candidate_length = (
                    clean_count(start, index + 1)
                )

                if candidate_length > max_chars:
                    break

                line.append(words[index])
                index += 1

            if not line:
                line = [words[start]]
                index = start + 1

            captions.append([line])
            start = index

        else:
            captions.append([best[0], best[1]])
            start += len(best[0]) + len(best[1])

    return captions

def build_timed_captions(
    words,
    max_chars,
    lines_per_caption,
    min_duration,
    gap_seconds,
):
    """Add timing to caption groups while preventing overlaps."""

    caption_groups = split_words_into_lines(
        words,
        max_chars,
        lines_per_caption,
    )

    timed_captions = []

    for index, group in enumerate(caption_groups):
        if lines_per_caption == 1:
            caption_words = group
        else:
            caption_words = [
                word
                for line in group
                for word in line
            ]

        if not caption_words:
            continue

        start = caption_words[0]["start"]
        natural_end = caption_words[-1]["end"]

        if index + 1 < len(caption_groups):
            next_group = caption_groups[index + 1]

            if lines_per_caption == 1:
                next_words = next_group
            else:
                next_words = [
                    word
                    for line in next_group
                    for word in line
                ]

            max_end = next_words[0]["start"] - gap_seconds
        else:
            max_end = float("inf")

        end = max(natural_end, start + min_duration)
        end = min(end, max_end)

        if end <= start:
            end = natural_end

        timed_captions.append({
            "start": start,
            "end": end,
            "lines": group,
        })

    return timed_captions


def format_srt_time(seconds):
    """Convert seconds to SRT's HH:MM:SS,mmm timestamp format."""

    milliseconds = int(round(seconds * 1000))

    hours = milliseconds // 3_600_000
    milliseconds %= 3_600_000

    minutes = milliseconds // 60_000
    milliseconds %= 60_000

    seconds_part = milliseconds // 1000
    milliseconds %= 1000

    return (
        f"{hours:02}:{minutes:02}:{seconds_part:02},"
        f"{milliseconds:03}"
    )


def caption_text(caption, lines_per_caption):
    """Convert a caption's word data into display text."""

    if lines_per_caption == 1:
        return " ".join(
            word["word"].strip()
            for word in caption["lines"]
        )

    return "\n".join(
        " ".join(word["word"].strip() for word in line)
        for line in caption["lines"]
    )


def write_srt(captions, output_path, lines_per_caption):
    """Write timed captions to an SRT file."""

    with open(output_path, "w", encoding="utf-8") as file:
        for number, caption in enumerate(captions, 1):
            start = format_srt_time(caption["start"])
            end = format_srt_time(caption["end"])
            text = caption_text(caption, lines_per_caption)

            file.write(
                f"{number}\n"
                f"{start} --> {end}\n"
                f"{text}\n\n"
            )


def save_srt(captions, output_path, lines_per_caption):
    """Save prepared captions to an SRT file."""

    write_srt(
        captions,
        output_path,
        lines_per_caption
    )

    return output_path

def build_caption_preview(
    result,
    video_path,
    max_chars,
    lines_per_caption,
    min_duration,
    gap_frames,
):
    """Build timed captions from an existing Whisper transcription."""

    words = get_all_words(result)

    fps = get_video_fps(video_path)
    gap_seconds = gap_frames / fps

    captions = build_timed_captions(
        words,
        max_chars,
        lines_per_caption,
        min_duration,
        gap_seconds,
    )

    return captions, fps, gap_seconds

def generate_captions(
    video_path,
    model_size,
    device,
    precision,
    max_chars,
    lines_per_caption,
    min_duration,
    gap_frames,
    progress_callback=None,
):
    """
    Main caption-generation pipeline.

    This function is deliberately independent of terminal input so the
    future GUI can call the same pipeline directly.
    """

    result = transcribe_video(
        video_path,
        model_size,
        device,
        precision,
        progress_callback,
    )

    if progress_callback:
        progress_callback("Building captions...", 75)

    captions, fps, gap_seconds = build_caption_preview(
        result,
        video_path,
        max_chars,
        lines_per_caption,
        min_duration,
        gap_frames,
    )

    if progress_callback:
        progress_callback("Preview ready", 100)

    return captions, fps, gap_seconds, result