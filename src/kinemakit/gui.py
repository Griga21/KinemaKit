"""Главное окно KinemaKit на PyQt6."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QFont, QPixmap
from PyQt6.QtWidgets import (
    QApplication, QComboBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout,
    QLabel, QLineEdit, QMainWindow, QMessageBox, QPushButton, QStackedWidget,
    QVBoxLayout, QWidget, QDialog, QProgressBar,
)

# При запуске как модуля работает относительный импорт, а при прямом запуске
# из VS Code/PyCharm — запасной абсолютный импорт из той же папки.
try:
    from .pipeline import run_csv_analysis
    from .pose_models import available_models, create_video_requests
    from .video_analysis import run_pose_analysis
except ImportError:
    from pipeline import run_csv_analysis
    from pose_models import available_models, create_video_requests
    from video_analysis import run_pose_analysis

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DOMAINS = {"Люди": "humans", "Животные": "animals", "Другие объекты": "generic"}
MODEL_CHOICES = {
    "RTMPose — быстрый анализ": ["rtmpose"],
    "ViTPose — точный анализ": ["vitpose"],
    "RTMPose и ViTPose — сравнить": ["rtmpose", "vitpose"],
}


class VideoAnalysisWorker(QThread):
    """Инференс запускается вне GUI-потока, поэтому окно остаётся отзывчивым."""
    progress = pyqtSignal(int, str)
    completed = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, video: Path, domain: str, models: list[str], output_dirs: list[Path]):
        super().__init__()
        self.video, self.domain, self.models, self.output_dirs = video, domain, models, output_dirs

    def run(self) -> None:
        outputs = []
        try:
            for index, (model, folder) in enumerate(zip(self.models, self.output_dirs)):
                offset = index * 100 / len(self.models)
                scale = 1 / len(self.models)
                self.progress.emit(round(offset), f"Запуск {model.upper()}")
                result = run_pose_analysis(
                    self.video, model, self.domain, folder,
                    lambda percent, text: self.progress.emit(round(offset + percent * scale), f"{model.upper()}: {text}"),
                )
                outputs.append(result)
            self.completed.emit(outputs)
        except Exception as error:
            self.failed.emit(str(error))


class FilePicker(QWidget):
    def __init__(self, caption: str, file_filter: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.file_filter = file_filter
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.path = QLineEdit()
        self.path.setPlaceholderText(caption)
        self.path.setReadOnly(True)
        browse = QPushButton("Выбрать файл")
        browse.clicked.connect(self.pick_file)
        layout.addWidget(self.path, 1)
        layout.addWidget(browse)

    def pick_file(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(self, "Выберите файл", str(PROJECT_ROOT), self.file_filter)
        if filename:
            self.path.setText(filename)

    def value(self) -> Path | None:
        return Path(self.path.text()) if self.path.text() else None


class KinemaKitWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("KinemaKit — анализ движения")
        self.resize(960, 640)
        self.setMinimumSize(800, 540)
        self.stack = QStackedWidget()
        self.setCentralWidget(self.stack)
        self.stack.addWidget(self.create_home())
        self.stack.addWidget(self.create_video_page())
        self.stack.addWidget(self.create_csv_page())
        self.worker: VideoAnalysisWorker | None = None
        self.apply_style()

    def page_shell(self, title: str, subtitle: str) -> tuple[QWidget, QVBoxLayout]:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(64, 46, 64, 42)
        back = QPushButton("← В главное меню")
        back.setObjectName("secondary")
        back.setMaximumWidth(180)
        back.clicked.connect(lambda: self.stack.setCurrentIndex(0))
        layout.addWidget(back, alignment=Qt.AlignmentFlag.AlignLeft)
        heading = QLabel(title)
        heading.setObjectName("heading")
        heading.setFont(QFont("Segoe UI", 24, QFont.Weight.DemiBold))
        description = QLabel(subtitle)
        description.setObjectName("subtitle")
        description.setWordWrap(True)
        layout.addSpacing(20)
        layout.addWidget(heading)
        layout.addWidget(description)
        layout.addSpacing(28)
        return page, layout

    def create_home(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(76, 64, 76, 64)
        layout.addStretch()
        title = QLabel("KinemaKit")
        title.setObjectName("title")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setFont(QFont("Segoe UI", 36, QFont.Weight.Bold))
        text = QLabel("Универсальная система: видео → траектории → математическая модель")
        text.setObjectName("subtitle")
        text.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(title)
        layout.addWidget(text)
        layout.addSpacing(44)
        cards = QGridLayout()
        cards.setHorizontalSpacing(22)
        cards.addWidget(self.make_card("▶", "Анализировать новое видео", "Загрузите видео и подготовьте запуск детектора и трекера.", 1), 0, 0)
        cards.addWidget(self.make_card("⌁", "Загрузить готовые траектории", "Импортируйте CSV от вашей нейросети и постройте признаки и модель.", 2), 0, 1)
        layout.addLayout(cards)
        layout.addStretch()
        footer = QLabel("Поддерживаются люди, животные и произвольные объекты")
        footer.setObjectName("subtitle")
        footer.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(footer)
        return page

    def make_card(self, icon: str, title: str, description: str, page_index: int) -> QFrame:
        card = QFrame()
        card.setObjectName("card")
        layout = QVBoxLayout(card)
        icon_label = QLabel(icon)
        icon_label.setObjectName("icon")
        heading = QLabel(title)
        heading.setObjectName("cardTitle")
        body = QLabel(description)
        body.setObjectName("subtitle")
        body.setWordWrap(True)
        button = QPushButton("Открыть")
        button.clicked.connect(lambda: self.stack.setCurrentIndex(page_index))
        layout.addWidget(icon_label)
        layout.addWidget(heading)
        layout.addWidget(body)
        layout.addStretch()
        layout.addWidget(button)
        return card

    def domain_box(self) -> QComboBox:
        box = QComboBox()
        box.addItems(DOMAINS.keys())
        return box

    def create_video_page(self) -> QWidget:
        page, layout = self.page_shell(
            "Анализ нового видео",
            "Выберите ролик и предметную область. Система сформирует файл задания для вашей модели детекции и трекинга.",
        )
        self.video_picker = FilePicker("Видео: MP4, AVI, MOV, MKV", "Видео (*.mp4 *.avi *.mov *.mkv)")
        self.video_domain = self.domain_box()
        self.pose_model = QComboBox()
        self.pose_model.addItems(MODEL_CHOICES.keys())
        self.model_hint = QLabel()
        self.model_hint.setObjectName("subtitle")
        self.model_hint.setWordWrap(True)
        self.pose_model.currentTextChanged.connect(self.update_model_hint)
        layout.addWidget(QLabel("Исходное видео"))
        layout.addWidget(self.video_picker)
        layout.addSpacing(12)
        layout.addWidget(QLabel("Что находится в кадре"))
        layout.addWidget(self.video_domain)
        layout.addSpacing(22)
        layout.addWidget(QLabel("Нейросеть для оценки позы"))
        layout.addWidget(self.pose_model)
        layout.addWidget(self.model_hint)
        self.update_model_hint()
        layout.addSpacing(22)
        self.video_action = QPushButton("Запустить анализ видео")
        self.video_action.clicked.connect(self.prepare_video_analysis)
        layout.addWidget(self.video_action)
        self.video_progress = QProgressBar()
        self.video_progress.setVisible(False)
        self.video_status = QLabel()
        self.video_status.setObjectName("subtitle")
        self.video_status.setVisible(False)
        layout.addWidget(self.video_progress)
        layout.addWidget(self.video_status)
        note = QLabel("Обработка запускается сразу: будут созданы CSV детекций и ключевых точек, видео со скелетом и карта траекторий. Готовые веса RTMPose/ViTPose рассчитаны на людей.")
        note.setObjectName("subtitle")
        note.setWordWrap(True)
        layout.addWidget(note)
        layout.addStretch()
        return page

    def update_model_hint(self) -> None:
        selected = MODEL_CHOICES[self.pose_model.currentText()]
        registry = available_models()
        if len(selected) == 2:
            self.model_hint.setText("Будут сформированы два независимых запуска с одинаковым видео — основа для честного сравнения.")
        else:
            self.model_hint.setText(registry[selected[0]]["strength"])

    def create_csv_page(self) -> QWidget:
        page, layout = self.page_shell(
            "Импорт готовых траекторий",
            "Загрузите CSV, выгруженный детектором/трекером. KinemaKit рассчитает скорость, путь и сводную модель.",
        )
        self.csv_picker = FilePicker("CSV с детекциями и треками", "CSV (*.csv)")
        self.csv_domain = self.domain_box()
        layout.addWidget(QLabel("CSV-файл"))
        layout.addWidget(self.csv_picker)
        layout.addSpacing(12)
        layout.addWidget(QLabel("Предметная область"))
        layout.addWidget(self.csv_domain)
        layout.addSpacing(22)
        action = QPushButton("Построить математическую модель")
        action.clicked.connect(self.analyze_csv)
        layout.addWidget(action)
        example = QLabel("Нужны столбцы: frame, track_id, class, x, y, width, height, confidence. time_s — необязателен.")
        example.setObjectName("subtitle")
        example.setWordWrap(True)
        layout.addWidget(example)
        layout.addStretch()
        return page

    def prepare_video_analysis(self) -> None:
        video = self.video_picker.value()
        if not video or not video.is_file():
            QMessageBox.warning(self, "Нет видео", "Сначала выберите существующий видеофайл.")
            return
        domain = DOMAINS[self.video_domain.currentText()]
        if domain != "humans":
            QMessageBox.warning(self, "Нужны специальные веса", "Стандартные RTMPose и ViTPose размечают людей. Для животных нужны AnimalPose-веса; выберите «Люди» для текущего запуска.")
            return
        models = MODEL_CHOICES[self.pose_model.currentText()]
        requests = create_video_requests(video, domain, models)
        self.video_action.setEnabled(False)
        self.video_progress.setValue(0)
        self.video_progress.setVisible(True)
        self.video_status.setText("Подготовка модели — при первом запуске веса могут скачиваться несколько минут.")
        self.video_status.setVisible(True)
        self.worker = VideoAnalysisWorker(video, domain, models, [path.parent for path in requests])
        self.worker.progress.connect(self.show_video_progress)
        self.worker.completed.connect(self.show_video_results)
        self.worker.failed.connect(self.show_video_error)
        self.worker.start()

    def show_video_progress(self, percent: int, text: str) -> None:
        self.video_progress.setValue(percent)
        self.video_status.setText(text)

    def show_video_error(self, message: str) -> None:
        self.video_action.setEnabled(True)
        self.video_status.setText("Анализ не завершён")
        QMessageBox.critical(self, "Ошибка анализа", message)

    def show_video_results(self, outputs: list[dict[str, Path]]) -> None:
        self.video_action.setEnabled(True)
        self.video_progress.setValue(100)
        self.video_status.setText("Готово: CSV, видео со скелетом и карта траекторий созданы.")
        first = outputs[0]
        dialog = QDialog(self)
        dialog.setWindowTitle("Визуализация траекторий")
        dialog.resize(820, 680)
        layout = QVBoxLayout(dialog)
        title = QLabel("Карта траекторий")
        title.setObjectName("cardTitle")
        layout.addWidget(title)
        image = QLabel()
        image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        pixmap = QPixmap(str(first["trajectories"]))
        image.setPixmap(pixmap.scaled(760, 510, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
        layout.addWidget(image)
        details = QLabel(f"CSV детекций: {first['detections']}\nCSV ключевых точек: {first['keypoints']}\nВидео со скелетом: {first['overlay']}")
        details.setObjectName("subtitle")
        details.setWordWrap(True)
        layout.addWidget(details)
        close = QPushButton("Закрыть")
        close.clicked.connect(dialog.accept)
        layout.addWidget(close)
        dialog.exec()

    def analyze_csv(self) -> None:
        csv_file = self.csv_picker.value()
        if not csv_file or not csv_file.is_file():
            QMessageBox.warning(self, "Нет CSV", "Сначала выберите существующий CSV-файл.")
            return
        try:
            domain = DOMAINS[self.csv_domain.currentText()]
            output = run_csv_analysis(csv_file, domain, PROJECT_ROOT)
        except Exception as error:  # Превращаем ошибку входных данных в понятное сообщение.
            QMessageBox.critical(self, "Не удалось выполнить анализ", str(error))
            return
        QMessageBox.information(self, "Анализ завершён", f"Результаты сохранены в:\n{output}\n\ntrajectory_features.csv — признаки\nmodel.json — математическая модель")

    def apply_style(self) -> None:
        self.setStyleSheet("""
            QWidget { background: #101828; color: #f8fafc; font: 15px 'Segoe UI'; }
            QLabel#title { color: #67e8f9; }
            QLabel#heading { color: #f8fafc; }
            QLabel#subtitle { color: #a8b5c7; font-size: 15px; }
            QLabel#cardTitle { font-size: 19px; font-weight: 700; color: #f8fafc; }
            QLabel#icon { font-size: 32px; color: #67e8f9; }
            QFrame#card { background: #172033; border: 1px solid #273652; border-radius: 14px; min-height: 220px; padding: 24px; }
            QPushButton { background: #06b6d4; color: #06222a; border: 0; border-radius: 8px; font-weight: 700; padding: 11px 18px; }
            QPushButton:hover { background: #67e8f9; }
            QPushButton#secondary { background: #273652; color: #d9e4f2; }
            QLineEdit, QComboBox { background: #172033; border: 1px solid #42536f; border-radius: 8px; padding: 10px; color: #f8fafc; min-height: 20px; }
            QComboBox QAbstractItemView { background: #172033; color: #f8fafc; }
        """)


def main() -> None:
    app = QApplication(sys.argv)
    app.setApplicationName("KinemaKit")
    window = KinemaKitWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
