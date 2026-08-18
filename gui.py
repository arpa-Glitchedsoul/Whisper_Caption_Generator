import os
import sys

from whisper_caption_generator import (
    generate_captions,
    build_caption_preview,
    save_srt,
    clear_model_cache,
)

from PySide6.QtCore import Qt, QObject, QThread, Signal
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QPlainTextEdit,
    QFormLayout,
    QGroupBox,
    QLabel,
    QMainWindow,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
    QFileDialog,
    QProgressBar,
    QMessageBox,
)


VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v"}


class DropLabel(QLabel):

    def __init__(self, window):
        super().__init__()
        self.window = window

        self.setText("Drag & Drop Video Here\n\nor click to browse")
        self.setAlignment(Qt.AlignCenter)
        self.setAcceptDrops(True)
        self.setMinimumHeight(180)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event):
        if not self.isEnabled():
            event.ignore()
            return

        files = event.mimeData().urls()

        if files:
            file_path = files[0].toLocalFile()
            extension = os.path.splitext(file_path)[1].lower()

            if os.path.isfile(file_path) and extension in VIDEO_EXTENSIONS:
                self.window.set_video(file_path)
            else:
                QMessageBox.warning(
                    self.window,
                    "Unsupported file",
                    "Please drop a supported video file "
                    f"({', '.join(sorted(VIDEO_EXTENSIONS))}).",
                )

        event.acceptProposedAction()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.window.browse_video()

        super().mousePressEvent(event)


class CaptionWorker(QObject):

    progress = Signal(str, int)
    finished = Signal(object, float, float, object)
    failed = Signal(str)

    def __init__(
        self,
        video_path,
        model,
        device,
        precision,
        max_chars,
        lines_per_caption,
        min_duration,
        gap_frames,
        cached_result=None
    ):
        super().__init__()

        self.video_path = video_path
        self.model = model
        self.device = device
        self.precision = precision
        self.max_chars = max_chars
        self.lines_per_caption = lines_per_caption
        self.min_duration = min_duration
        self.gap_frames = gap_frames
        self.cached_result = cached_result
    def run(self):
        try:

            if self.cached_result is not None:

                self.progress.emit(
                    "Using cached transcription...",
                    15
                )

                captions, fps, gap_seconds = build_caption_preview(
                    self.cached_result,
                    self.video_path,
                    self.max_chars,
                    self.lines_per_caption,
                    self.min_duration,
                    self.gap_frames,
                )

                self.progress.emit(
                    "Preview ready",
                    100
                )

                result = self.cached_result

            else:

                captions, fps, gap_seconds, result = generate_captions(
                    self.video_path,
                    self.model,
                    self.device,
                    self.precision,
                    self.max_chars,
                    self.lines_per_caption,
                    self.min_duration,
                    self.gap_frames,
                    self.report_progress,
                )

            self.finished.emit(
                captions,
                fps,
                gap_seconds,
                result,
            )

        except Exception as error:
            self.failed.emit(str(error))
    def report_progress(self, message, value):
        self.progress.emit(message, value)

class CaptionWindow(QMainWindow):

    def __init__(self):
        super().__init__()

        self.setWindowTitle("Whisper Caption Generator")
        self.setMinimumSize(750, 600)

        self.video_path = None
        self.thread = None
        self.worker = None
        self.transcription_cache = None
        self.transcription_cache_key = None
        self.preview_captions = None
        self.preview_lines = 1
        self.is_generating = False

        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        main_layout = QVBoxLayout(central_widget)

        self.drop_area = DropLabel(self)
        main_layout.addWidget(self.drop_area)

        settings_group = QGroupBox("Caption Settings")
        settings_layout = QFormLayout()

        self.model_box = QComboBox()
        self.model_box.addItems([
            "Small",
            "Medium",
        ])

        self.device_box = QComboBox()
        self.device_box.addItems([
            "Auto",
            "CUDA",
            "CPU",
        ])

        self.precision_box = QComboBox()
        self.precision_box.addItems([
            "FP32",
            "FP16",
            "BF16",
        ])

        self.max_chars_spin = QSpinBox()
        self.max_chars_spin.setRange(1, 200)
        self.max_chars_spin.setValue(20)

        self.min_duration_spin = QDoubleSpinBox()
        self.min_duration_spin.setRange(0.0, 30.0)
        self.min_duration_spin.setSingleStep(0.1)
        self.min_duration_spin.setValue(1.0)

        self.gap_spin = QSpinBox()
        self.gap_spin.setRange(0, 60)
        self.gap_spin.setValue(5)

        self.lines_box = QComboBox()
        self.lines_box.addItems([
            "Single",
            "Double",
        ])

        settings_layout.addRow("Model:", self.model_box)
        settings_layout.addRow("Device:", self.device_box)
        settings_layout.addRow("Precision:", self.precision_box)
        settings_layout.addRow("Max characters:", self.max_chars_spin)
        settings_layout.addRow("Minimum duration:", self.min_duration_spin)
        settings_layout.addRow("Gap (frames):", self.gap_spin)
        settings_layout.addRow("Lines:", self.lines_box)

        settings_group.setLayout(settings_layout)
        main_layout.addWidget(settings_group)

        self.generate_button = QPushButton("Generate Preview")
        self.generate_button.setMinimumHeight(45)
        self.generate_button.setEnabled(False)
        self.generate_button.clicked.connect(self.generate_srt)

        main_layout.addWidget(self.generate_button)
        self.progress_label = QLabel("Ready")
        main_layout.addWidget(self.progress_label)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        main_layout.addWidget(self.progress_bar)

        self.preview = QPlainTextEdit()
        self.preview.setReadOnly(True)
        self.preview.setPlaceholderText(
            "Generated captions will appear here..."
        )

        main_layout.addWidget(self.preview)
        self.save_button = QPushButton("Save SRT")
        self.save_button.setMinimumHeight(45)
        self.save_button.setEnabled(False)
        self.save_button.clicked.connect(self.save_preview)

        main_layout.addWidget(self.save_button)
        self.model_box.currentIndexChanged.connect(
            self.clear_transcription_cache
        )

        self.device_box.currentIndexChanged.connect(
            self.clear_transcription_cache
        )

        self.precision_box.currentIndexChanged.connect(
            self.clear_transcription_cache
        )

    def set_video(self, file_path):
        if self.is_generating:
            return

        self.video_path = file_path
        self.transcription_cache = None
        self.transcription_cache_key = None
        self.preview.clear()

        self.preview_captions = None
        self.preview_lines = 1
        self.save_button.setEnabled(False)
        filename = os.path.basename(file_path)

        self.drop_area.setText(
            f"✓ Video ready\n\n{filename}"
        )

        self.generate_button.setEnabled(True)

    def clear_transcription_cache(self):
        """Clear cached transcription and loaded Whisper models."""

        self.transcription_cache = None
        self.transcription_cache_key = None

        clear_model_cache()

    def browse_video(self):
        extension_filter = " ".join(
            f"*{extension}" for extension in sorted(VIDEO_EXTENSIONS)
        )

        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Video",
            "",
            f"Video Files ({extension_filter})"
        )

        if file_path:
            self.set_video(file_path)

    def generate_srt(self):

        if not self.video_path:
            return

        model = self.model_box.currentText().lower()
        device = self.device_box.currentText().lower()
        precision = self.precision_box.currentText().lower()

        max_chars = self.max_chars_spin.value()
        min_duration = self.min_duration_spin.value()
        gap_frames = self.gap_spin.value()

        lines_per_caption = (
            2
            if self.lines_box.currentText() == "Double"
            else 1
        )

        self.is_generating = True
        self.drop_area.setEnabled(False)
        self.generate_button.setEnabled(False)
        self.generate_button.setText("Generating...")
        cache_key = (
            self.video_path,
            model,
            device,
            precision,
        )

        cached_result = None

        if self.transcription_cache_key == cache_key:
            cached_result = self.transcription_cache

        self.thread = QThread()
        self.worker = CaptionWorker(
            self.video_path,
            model,
            device,
            precision,
            max_chars,
            lines_per_caption,
            min_duration,
            gap_frames,
            cached_result,
        )

        self.worker.moveToThread(self.thread)

        self.thread.started.connect(self.worker.run)

        self.worker.progress.connect(self.update_progress)
        self.worker.finished.connect(self.generation_finished)
        self.worker.failed.connect(self.generation_failed)

        self.worker.finished.connect(self.thread.quit)
        self.worker.failed.connect(self.thread.quit)

        self.worker.finished.connect(self.worker.deleteLater)
        self.worker.failed.connect(self.worker.deleteLater)

        self.thread.finished.connect(self.thread.deleteLater)
        self.thread.finished.connect(self.thread_finished)
        self.thread.start()

    def generation_finished(self, captions, fps, gap_seconds, result):

        self.transcription_cache = result
        self.transcription_cache_key = (
            self.video_path,
            self.model_box.currentText().lower(),
            self.device_box.currentText().lower(),
            self.precision_box.currentText().lower(),
        )
        self.preview_captions = captions
        self.preview_lines = (
            2 if self.lines_box.currentText() == "Double"
         else 1
        )
        self.preview.clear()

        lines_per_caption = self.preview_lines

        for number, caption in enumerate(captions, 1):

            start = caption["start"]
            end = caption["end"]

            if lines_per_caption == 1:
                text = " ".join(
                    word["word"].strip()
                    for word in caption["lines"]
                )
            else:
                text = "\n".join(
                    " ".join(
                        word["word"].strip()
                        for word in line
                    )
                    for line in caption["lines"]
                )

            self.preview.appendPlainText(
                f"{number:03}   {start:.2f}s → {end:.2f}s\n"
                f"{text}\n"
            )

        self.is_generating = False
        self.drop_area.setEnabled(True)
        self.drop_area.setText(
            f"✓ Preview ready"
        )

        self.generate_button.setEnabled(True)
        self.generate_button.setText("Generate Preview")
        self.save_button.setEnabled(True)

    def save_preview(self):
        if self.preview_captions is None:
            return

        output_path = os.path.splitext(
            self.video_path
        )[0] + ".srt"

        if os.path.exists(output_path):

            message = QMessageBox(self)

            message.setWindowTitle("File already exists")
            message.setText(
                f"{os.path.basename(output_path)} already exists."
            )
            message.setInformativeText(
                "Do you want to replace it or create a new copy?"
            )

            replace_button = message.addButton(
                "Replace",
                QMessageBox.AcceptRole
            )

            new_button = message.addButton(
                "Create New",
                QMessageBox.ActionRole
            )

            message.addButton(
                "Cancel",
                QMessageBox.RejectRole
            )

            message.exec()

            clicked_button = message.clickedButton()

            if clicked_button is replace_button:
                pass

            elif clicked_button is new_button:

                base, extension = os.path.splitext(output_path)

                number = 1

                while True:
                    new_path = f"{base} ({number}){extension}"

                    if not os.path.exists(new_path):
                        output_path = new_path
                        break

                    number += 1

            else:
                return

        save_srt(
            self.preview_captions,
            output_path,
            self.preview_lines
        )

        self.drop_area.setText(
            f"✓ SRT saved\n\n"
            f"{os.path.basename(output_path)}"
        )

    def generation_failed(self, error):

        self.is_generating = False
        self.drop_area.setEnabled(True)
        self.drop_area.setText(
            f"⚠ Generation failed\n\n{error}"
        )

        self.generate_button.setEnabled(True)
        self.generate_button.setText("Generate Preview")

    def update_progress(self, message, value):
        self.progress_label.setText(message)
        self.progress_bar.setValue(value)

    def thread_finished(self):
        self.worker = None
        self.thread = None

def main():
    app = QApplication(sys.argv)

    window = CaptionWindow()
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()