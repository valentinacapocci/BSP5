"""One window for importing, queue order, cue refinement and listening."""

import traceback

from PySide6.QtCore import Qt, QThread, Signal, QUrl
from PySide6.QtGui import (
    QColor,
    QDesktopServices,
    QPainter,
    QPen,
)
from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QListWidget,
    QFileDialog,
    QPlainTextEdit,
    QLineEdit,
    QComboBox,
    QSlider,
    QSplitter,
    QMessageBox,
    QInputDialog,
    QAbstractItemView,
)

from database import (
    OUTPUT,
    tracks,
    rate,
    save_queue,
    load_queue,
    save_pair,
    load_pair,
)
from importer import import_audio
from analyzer import prepare
from transition_planner import choose
from audio_engine import render_pair, render_queue
from player import Player


def clock(seconds):
    seconds = max(0, int(seconds))
    return f"{seconds // 60}:{seconds % 60:02}"


def cue(text):
    text = text.strip()

    if not text:
        return None

    parts = text.split(":")

    if len(parts) == 1:
        value = float(parts[0])
    elif len(parts) == 2:
        value = 60 * float(parts[0]) + float(parts[1])
    else:
        raise ValueError(
            "Enter a cue as m:ss or seconds, "
            "or leave it blank for automatic."
        )

    if value < 0:
        raise ValueError("Cue times must be nonnegative.")

    return value


class Job(QThread):
    message = Signal(str)
    result = Signal(object)
    failed = Signal(str)

    def __init__(self, function, parent=None):
        super().__init__(parent)
        self.function = function

    def run(self):
        try:
            result = self.function(self.message.emit)
            self.result.emit(result)
        except Exception:
            self.failed.emit(traceback.format_exc())


class Timeline(QWidget):
    def __init__(self):
        super().__init__()
        self.plan = None
        self.setMinimumHeight(100)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#171c2c"))
        painter.setPen(QColor("#b8c2d9"))

        if not self.plan:
            painter.drawText(
                18,
                35,
                "Prepare a pair to see its transition timing.",
            )
            return

        plan = self.plan
        lead = plan["preview_overlap_seconds"]
        switch = plan["preview_switch_seconds"]
        end = lead + plan["rendered_seconds"] + 8

        scale = (self.width() - 40) / max(1, end)

        a_end = (
            switch
            + plan["a_end"]
            - plan["a_switch"]
        )

        painter.setPen(QPen(QColor("#a899ff"), 12))
        painter.drawLine(
            20,
            42,
            int(20 + a_end * scale),
            42,
        )

        painter.setPen(QPen(QColor("#59d9bf"), 12))
        painter.drawLine(
            int(20 + lead * scale),
            68,
            self.width() - 20,
            68,
        )

        painter.setPen(QColor("#ffffff"))

        switch_x = int(20 + switch * scale)
        painter.drawLine(switch_x, 26, switch_x, 85)

        painter.drawText(20, 20, "A")
        painter.drawText(
            int(20 + lead * scale),
            96,
            "B enters",
        )
        painter.drawText(
            int(25 + switch * scale),
            23,
            "Switch",
        )


class Window(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle(
            "BSP5 · Adaptive Music Transitions"
        )
        self.resize(1180, 850)

        self.player = Player(self)
        self.worker = None
        self.library = []
        self.queue_ids = []
        self.last = None
        self.listen_mode = "adaptive"

        main = QWidget()
        self.setCentralWidget(main)
        layout = QVBoxLayout(main)

        title = QLabel("Adaptive Music Transitions")
        title.setStyleSheet(
            "font-size:25px;"
            "font-weight:600;"
            "padding:8px"
        )
        layout.addWidget(title)

        layout.addWidget(QLabel(
            "Choose the songs. Keep their order. "
            "Prepare the handovers before playback."
        ))

        split = QSplitter()
        layout.addWidget(split, 2)

        left = QWidget()
        right = QWidget()
        split.addWidget(left)
        split.addWidget(right)

        left_layout = QVBoxLayout(left)
        right_layout = QVBoxLayout(right)

        left_layout.addWidget(QLabel("YOUR MUSIC"))

        self.songs = QListWidget()
        self.songs.setSelectionMode(
            QAbstractItemView.SelectionMode.ExtendedSelection
        )
        left_layout.addWidget(self.songs)

        row = QHBoxLayout()
        left_layout.addLayout(row)

        self.import_button = self.button(
            "Import audio",
            self.import_files,
            row,
        )
        self.add_button = self.button(
            "Add to queue →",
            self.add_to_queue,
            row,
        )

        right_layout.addWidget(QLabel(
            "PLAYBACK ORDER · select A; "
            "the following song is B"
        ))

        self.queue = QListWidget()
        right_layout.addWidget(self.queue)

        row = QHBoxLayout()
        right_layout.addLayout(row)

        self.up_button = self.button(
            "↑",
            lambda: self.move(-1),
            row,
        )
        self.down_button = self.button(
            "↓",
            lambda: self.move(1),
            row,
        )
        self.remove_button = self.button(
            "Remove",
            self.remove,
            row,
        )

        controls = QHBoxLayout()
        layout.addLayout(controls)

        controls.addWidget(QLabel("A switch near"))

        self.a_cue = QLineEdit()
        self.a_cue.setPlaceholderText("Auto · e.g. 2:20")
        controls.addWidget(self.a_cue)

        controls.addWidget(QLabel("B arrival near"))

        self.b_cue = QLineEdit()
        self.b_cue.setPlaceholderText("Auto · e.g. 0:09")
        controls.addWidget(self.b_cue)

        controls.addWidget(QLabel("Intro bars"))

        self.bars = QComboBox()
        self.bars.addItems(["1", "2", "4"])
        self.bars.setCurrentText("2")
        controls.addWidget(self.bars)

        self.style = QComboBox()
        self.style.addItems([
            "Auto",
            "Beat blend",
            "Stem handover",
        ])
        controls.addWidget(self.style)

        row = QHBoxLayout()
        layout.addLayout(row)

        self.preview_button = self.button(
            "Prepare selected pair",
            self.preview,
            row,
        )
        self.auto_button = self.button(
            "Find automatic mix",
            self.auto_preview,
            row,
        )
        self.queue_button = self.button(
            "Prepare full queue",
            self.full_queue,
            row,
        )
        self.folder_button = self.button(
            "Open output folder",
            lambda: QDesktopServices.openUrl(
                QUrl.fromLocalFile(str(OUTPUT))
            ),
            row,
        )

        self.timeline = Timeline()
        layout.addWidget(self.timeline)

        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        self.details.setPlaceholderText(
            "Cue decisions and warnings will appear here. "
            "First analysis downloads pretrained models "
            "and can take several minutes."
        )
        layout.addWidget(self.details, 1)

        row = QHBoxLayout()
        layout.addLayout(row)

        self.play_button = self.button(
            "Play / pause",
            self.player.toggle,
            row,
        )
        self.adaptive_button = self.button(
            "Hear adaptive",
            lambda: self.listen("adaptive"),
            row,
        )
        self.baseline_button = self.button(
            "Hear fixed crossfade",
            lambda: self.listen("fixed"),
            row,
        )
        self.rating_button = self.button(
            "Rate this version",
            self.rating,
            row,
        )

        self.seek = QSlider(Qt.Orientation.Horizontal)
        row.addWidget(self.seek, 1)

        self.time_label = QLabel("0:00 / 0:00")
        row.addWidget(self.time_label)

        self.volume = QSlider(Qt.Orientation.Horizontal)
        self.volume.setRange(0, 100)
        self.volume.setValue(75)
        self.volume.setMaximumWidth(100)

        row.addWidget(QLabel("Volume"))
        row.addWidget(self.volume)

        self.volume.valueChanged.connect(
            lambda value: self.player.audio.setVolume(
                value / 100
            )
        )

        self.seek.sliderReleased.connect(
            lambda: self.player.media.setPosition(
                self.seek.value()
            )
        )

        self.player.media.positionChanged.connect(
            self.position
        )

        self.player.media.durationChanged.connect(
            lambda value: self.seek.setRange(0, value)
        )

        self.player.media.errorOccurred.connect(
            lambda error, message: self.log(
                "Playback error: " + message
            )
        )

        self.statusBar().showMessage(
            "Ready · local audio only"
        )

        self.refresh()

        by_id = {
            item["id"]: item
            for item in self.library
        }

        self.queue_ids = [
            track_id
            for track_id in load_queue()
            if track_id in by_id
        ]

        for track_id in self.queue_ids:
            self.queue.addItem(
                by_id[track_id]["title"]
            )

        self.queue.currentRowChanged.connect(
            self.restore_pair
        )

        if self.queue_ids:
            self.queue.setCurrentRow(0)

    def button(self, text, function, layout):
        button = QPushButton(text)
        button.clicked.connect(function)
        layout.addWidget(button)
        return button

    def log(self, text):
        self.details.appendPlainText(text)
        self.statusBar().showMessage(text[-180:])

    def refresh(self):
        self.library = tracks()
        self.songs.clear()

        for item in self.library:
            status = (
                "  ·  analysed"
                if item["analysis"]
                else ""
            )

            self.songs.addItem(
                f'{item["title"]}  ·  '
                f'{clock(item["duration"])}'
                + status
            )

    def run_job(self, function, done):
        if self.worker is not None:
            return

        self.player.media.stop()
        self.player.media.setSource(QUrl())

        for button in self.busy_buttons():
            button.setEnabled(False)

        job = Job(function, self)
        self.worker = job

        job.message.connect(self.log)
        job.result.connect(done)
        job.failed.connect(self.failed)
        job.finished.connect(self.job_finished)
        job.start()

    def busy_buttons(self):
        return [
            self.import_button,
            self.add_button,
            self.up_button,
            self.down_button,
            self.remove_button,
            self.preview_button,
            self.auto_button,
            self.queue_button,
            self.adaptive_button,
            self.baseline_button,
            self.play_button,
        ]

    def job_finished(self):
        self.worker.deleteLater()
        self.worker = None

        for button in self.busy_buttons():
            button.setEnabled(True)

        self.refresh()

    def failed(self, message):
        self.log(message)

        QMessageBox.critical(
            self,
            "Could not complete the operation",
            message.splitlines()[-1],
        )

    def import_files(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Import local music",
            "",
            "Audio (*.mp3 *.wav *.flac *.m4a "
            "*.ogg *.aac *.aiff)",
        )

        if paths:
            self.run_job(
                lambda report: import_audio(paths, report),
                lambda result: self.log(
                    f"Imported {len(result)} song(s)."
                ),
            )

    def add_to_queue(self):
        selected = sorted(
            self.songs.selectedIndexes(),
            key=lambda index: index.row(),
        )

        for index in selected:
            item = self.library[index.row()]
            self.queue_ids.append(item["id"])
            self.queue.addItem(item["title"])

        if (
            self.queue.currentRow() < 0
            and self.queue.count()
        ):
            self.queue.setCurrentRow(0)

        save_queue(self.queue_ids)

    def move(self, delta):
        row = self.queue.currentRow()
        other = row + delta

        if row >= 0 and 0 <= other < len(self.queue_ids):
            self.queue_ids[row], self.queue_ids[other] = (
                self.queue_ids[other],
                self.queue_ids[row],
            )

            item = self.queue.takeItem(row)
            self.queue.insertItem(other, item)
            self.queue.setCurrentRow(other)

            save_queue(self.queue_ids)

    def remove(self):
        row = self.queue.currentRow()

        if row >= 0:
            self.queue.takeItem(row)
            self.queue_ids.pop(row)
            save_queue(self.queue_ids)

    def restore_pair(self, index):
        if (
            index < 0
            or index + 1 >= len(self.queue_ids)
        ):
            return

        options = load_pair(
            self.queue_ids[index],
            self.queue_ids[index + 1],
        )

        for widget, key in (
            (self.a_cue, "near_a"),
            (self.b_cue, "near_b"),
        ):
            value = options.get(key)

            widget.setText(
                "" if value is None else str(value)
            )

        self.bars.setCurrentText(
            str(options.get("bars", 2))
        )

        styles = ["auto", "blend", "handover"]

        self.style.setCurrentIndex(
            styles.index(options.get("style", "auto"))
        )

    def settings(self):
        styles = ["auto", "blend", "handover"]

        return {
            "near_a": cue(self.a_cue.text()),
            "near_b": cue(self.b_cue.text()),
            "bars": int(self.bars.currentText()),
            "style": styles[self.style.currentIndex()],
        }

    def queued_tracks(self):
        lookup = {
            item["id"]: item
            for item in self.library
        }

        return [
            lookup[track_id]
            for track_id in self.queue_ids
        ]

    def auto_preview(self):
        self.a_cue.clear()
        self.b_cue.clear()
        self.preview()

    def preview(self):
        index = self.queue.currentRow()
        songs = self.queued_tracks()

        if index < 0 or index + 1 >= len(songs):
            QMessageBox.information(
                self,
                "Select a pair",
                "Select A in the queue. It needs another "
                "song directly after it.",
            )
            return

        try:
            options = self.settings()
        except ValueError as error:
            QMessageBox.warning(
                self,
                "Invalid cue",
                str(error),
            )
            return

        first, second = songs[index:index + 2]

        def work(report):
            a = prepare(first, report)
            b = prepare(second, report)
            plan = choose(a, b, **options)

            folder = OUTPUT / (
                f'pair-{first["id"]}-{second["id"]}'
            )

            result = render_pair(
                a,
                b,
                plan,
                folder,
                report,
            )

            save_pair(
                first["id"],
                second["id"],
                options,
            )

            return result

        self.run_job(work, self.preview_ready)

    def preview_ready(self, result):
        self.last = result
        adaptive, baseline, plan = result

        self.timeline.plan = plan
        self.timeline.update()

        labels = {
            "beat_blend": "Beat-matched blend",
            "stem_handover": "Instrument handover",
            "crossfade": "Short crossfade",
        }

        label = labels[plan["strategy"]]

        summary = (
            f'{plan["a_title"]} → {plan["b_title"]}\n'
            f"{label} · "
            f'A switch {clock(plan["a_switch"])} · '
            f'B arrival {clock(plan["b_cue"])}\n'
            f'Instrument overlap {plan["overlap"]:.2f}s · '
            f'A ending {plan.get("a_tempo_rate", 1.0):.3f}× · '
            f'B entry {plan["rate"]:.3f}×\n'
        )

        if plan.get("rules_version") == 3:
            tease_names = {
                "melodic": "melody",
                "texture": "instrumental",
                "percussion": "percussion",
            }

            tease_status = (
                "Filtered "
                if plan["tease"]["enabled"]
                else "Disabled "
            )

            arrival = (
                "Estimated drop"
                if plan["arrival_type"] == "estimated_drop"
                else "Section entry"
            )

            summary += (
                tease_status
                + tease_names[plan["tease"]["mode"]]
                + " tease · "
                + arrival
                + "\n"
            )

        summary += (
            "\n"
            + "\n".join(plan["reasons"])
            + "\n\n"
            + "\n".join(
                "Check: " + warning
                for warning in plan["warnings"]
            )
        )

        self.details.setPlainText(summary)

        self.log(
            "Preview ready. Use Hear adaptive "
            "or Hear fixed crossfade."
        )

    def full_queue(self):
        songs = self.queued_tracks()

        if len(songs) < 2:
            QMessageBox.information(
                self,
                "Queue",
                "Add at least two songs.",
            )
            return

        bars = int(self.bars.currentText())
        styles = ["auto", "blend", "handover"]
        style = styles[self.style.currentIndex()]

        def work(report):
            analyses = [
                prepare(item, report)
                for item in songs
            ]

            options = {
                index: load_pair(a["id"], b["id"])
                for index, (a, b) in enumerate(
                    zip(songs, songs[1:])
                )
            }

            return render_queue(
                analyses,
                OUTPUT / "queue-mix.wav",
                report,
                bars,
                style,
                options,
            )

        self.run_job(work, self.queue_ready)

    def queue_ready(self, path):
        self.log("Queue ready: " + path)
        self.player.open(path)

    def listen(self, mode):
        if self.last:
            self.listen_mode = mode

            index = 0 if mode == "adaptive" else 1
            self.player.open(self.last[index])

    def rating(self):
        if not self.last:
            return

        score, ok = QInputDialog.getInt(
            self,
            "Listening score",
            "Overall transition quality (1–5)",
            3,
            1,
            5,
        )

        if ok:
            note, accepted = QInputDialog.getText(
                self,
                "Listening note",
                "What worked or sounded wrong?",
            )

            if accepted:
                plan = self.last[2]

                rate(
                    plan["a_title"]
                    + " → "
                    + plan["b_title"],
                    self.listen_mode,
                    score,
                    note,
                )

                self.log("Listening score saved.")

    def position(self, value):
        if not self.seek.isSliderDown():
            self.seek.setValue(value)

        self.time_label.setText(
            f"{clock(value / 1000)} / "
            f"{clock(self.player.media.duration() / 1000)}"
        )

    def closeEvent(self, event):
        if self.worker is not None:
            QMessageBox.information(
                self,
                "Processing audio",
                "Please let the current operation "
                "finish before closing.",
            )

            event.ignore()

        else:
            self.player.media.stop()
            event.accept()


def launch():
    app = QApplication.instance() or QApplication([])
    app.setStyle("Fusion")

    app.setStyleSheet("""
        QWidget {
            background: #101522;
            color: #e6eaf4;
            font-size: 13px;
        }

        QPushButton {
            background: #29354c;
            padding: 9px 13px;
            border-radius: 5px;
        }

        QPushButton:hover {
            background: #3e5273;
        }

        QPushButton:disabled {
            color: #788196;
            background: #202737;
        }

        QListWidget,
        QPlainTextEdit,
        QLineEdit,
        QComboBox {
            background: #1a2132;
            padding: 6px;
            border: 1px solid #333f58;
        }

        QListWidget::item:selected {
            background: #514985;
        }

        QSlider::groove:horizontal {
            background: #36435a;
            height: 5px;
        }

        QSlider::handle:horizontal {
            background: #b4a4ff;
            width: 12px;
            margin: -4px 0;
            border-radius: 5px;
        }
    """)

    window = Window()
    window.show()

    return app.exec()