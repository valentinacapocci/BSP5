"""The BSP5 library, session queue, and Now Playing window."""

import logging
import os
from pathlib import Path
import traceback

from PySide6.QtCore import QProcess, QSettings, QSize, Qt, QThread, Signal
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView, QAbstractSlider, QApplication, QButtonGroup, QComboBox,
    QDoubleSpinBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit, QListWidget,
    QListWidgetItem, QMainWindow, QMenu, QPushButton, QSizePolicy, QSlider,
    QStackedWidget, QToolButton, QVBoxLayout, QWidget,
)

from database import tracks
from importer import import_audio
from player import Player, track_key

log = logging.getLogger(__name__)
ENTRY = Qt.ItemDataRole.UserRole


def clock(milliseconds):
    seconds = max(0, milliseconds // 1000)
    return f"{seconds // 60}:{seconds % 60:02}"


def transport_icon(name, color):
    pixmap = QPixmap(24, 24)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(QPen(QColor(color), 1.6))
    painter.setBrush(QColor(color))
    if name == "pause":
        painter.drawRoundedRect(7, 5, 3, 14, 1, 1)
        painter.drawRoundedRect(14, 5, 3, 14, 1, 1)
    else:
        path = QPainterPath()
        if name == "previous":
            path.moveTo(17, 5)
            path.lineTo(7, 12)
            path.lineTo(17, 19)
            painter.drawLine(4, 5, 4, 19)
        else:
            path.moveTo(7, 5)
            path.lineTo(18, 12)
            path.lineTo(7, 19)
            if name == "next":
                painter.drawLine(21, 5, 21, 19)
        path.closeSubpath()
        painter.drawPath(path)
    painter.end()
    return QIcon(pixmap)


class TrackLabel(QLabel):
    """Fit a track title to its available width and expose the full text on hover."""

    def __init__(self, text="", parent=None):
        super().__init__(parent)
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.set_full_text(text)

    def set_full_text(self, text):
        self.full_text = text
        self.setAccessibleName(text)
        self.update_text()

    def update_text(self):
        visible = self.fontMetrics().elidedText(
            self.full_text, Qt.TextElideMode.ElideRight, self.contentsRect().width()
        )
        self.setText(visible)
        self.setToolTip(self.full_text if visible != self.full_text else "")

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.update_text()


class ArtworkFrame(QWidget):
    """Allocate space in the layout while keeping the artwork square."""

    def __init__(self, cover, resized):
        super().__init__()
        self.cover = cover
        self.cover.setParent(self)
        self.resized = resized
        self.setMinimumSize(112, 112)
        self.setMaximumSize(302, 302)

    def sizeHint(self):
        return self.maximumSize()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        size = min(self.width(), self.height())
        self.cover.setFixedSize(size, size)
        self.cover.move((self.width() - size) // 2, (self.height() - size) // 2)
        self.resized()


class ImportJob(QThread):
    imported = Signal(int)
    completed = Signal(str)

    def __init__(self, paths, parent):
        super().__init__(parent)
        self.paths = paths

    def run(self):
        try:
            ids = import_audio(self.paths, log.debug, self.imported.emit)
            message = f"Imported {len(ids)} track(s)."
        except Exception:
            log.debug(traceback.format_exc())
            message = "Could not import one or more files. Check that the audio is readable."
        self.completed.emit(message)


class QueueList(QListWidget):
    reordered = Signal()

    def dropEvent(self, event):
        super().dropEvent(event)
        if event.isAccepted():
            self.reordered.emit()


class Window(QMainWindow):
    def __init__(self, preferences=None):
        super().__init__()
        self.setWindowTitle("BSP5 | Adaptive Music Player")
        self.resize(1160, 820)
        self.player = Player(self)
        self.prefs = preferences if preferences is not None else QSettings("BSP5", "Adaptive Music Player")
        self.library = {}
        self.preparation_labels = {}
        self.entries = {}
        self.entry_number = 0
        self.active_entry = None
        self.display_key = None
        self.drag_entry = None
        self.import_job = None
        self.closing = False
        self.cover_cache = {}
        self.cover_job = None
        self.cover_paths = (None, None)

        root = QWidget()
        self.setCentralWidget(root)
        main = QVBoxLayout(root)
        main.setContentsMargins(0, 0, 0, 0)
        main.setSpacing(0)
        body = QHBoxLayout()
        body.setSpacing(0)
        main.addLayout(body, 1)
        body.addWidget(self.build_sidebar())
        self.pages = QStackedWidget()
        self.pages.addWidget(self.build_now_playing())
        self.pages.addWidget(self.build_library())
        self.pages.addWidget(self.build_queue())
        self.pages.addWidget(self.build_settings())
        body.addWidget(self.pages, 1)
        main.addWidget(self.build_transport())
        self.player.changed.connect(self.refresh_playback)
        self.player.preparation_finished.connect(self.finish_close)
        self.player.track_preparation_changed.connect(self.refresh_track_status)
        self.refresh_library()
        self.update_queue()
        self.apply_settings(persist=False)

    def build_sidebar(self):
        sidebar = QWidget()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(186)
        layout = QVBoxLayout(sidebar)
        layout.setContentsMargins(16, 21, 16, 20)
        layout.setSpacing(7)
        brand = QLabel("BSP5")
        brand.setObjectName("brand")
        layout.addWidget(brand)
        layout.addSpacing(23)
        self.navigation = QButtonGroup(self)
        for index, name in enumerate(("Now Playing", "Library", "Queue", "Settings")):
            button = QPushButton(name)
            button.setProperty("nav", True)
            button.setCheckable(True)
            self.navigation.addButton(button, index)
            layout.addWidget(button)
        self.navigation.button(0).setChecked(True)
        self.navigation.idClicked.connect(lambda index: self.pages.setCurrentIndex(index))
        layout.addStretch()
        label = QLabel("Local music")
        label.setProperty("secondary", True)
        layout.addWidget(label)
        return sidebar

    def panel(self, title, action=None):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(28, 18, 28, 18)
        layout.setSpacing(14)
        header = QHBoxLayout()
        heading = QLabel(title)
        heading.setProperty("heading", True)
        header.addWidget(heading, 1)
        if action:
            label, function = action
            header.addWidget(self.button(label, function))
        layout.addLayout(header)
        return widget, layout

    def show_queue(self):
        self.navigation.button(2).click()

    def build_now_playing(self):
        page, layout = self.panel("Now Playing", ("Queue", self.show_queue))
        layout.addStretch(1)
        self.cover = self.artwork(112)
        artwork = ArtworkFrame(self.cover, self.paint_covers)
        layout.addWidget(artwork, 8, alignment=Qt.AlignmentFlag.AlignHCenter)
        self.title = TrackLabel("Nothing playing")
        self.title.setObjectName("trackTitle")
        self.title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.title)
        self.artist = TrackLabel()
        self.artist.setObjectName("artist")
        self.artist.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.artist)
        self.transition_status = self.label("", "transitionStatus")
        self.transition_status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.transition_status.setWordWrap(True)
        self.transition_status.setMinimumHeight(self.transition_status.fontMetrics().height())
        layout.addWidget(self.transition_status)
        layout.addStretch(3)

        next_track = QWidget()
        next_track.setObjectName("upNext")
        next_track.setMaximumWidth(670)
        row = QHBoxLayout(next_track)
        row.setContentsMargins(0, 12, 0, 0)
        row.setSpacing(13)
        self.next_cover = self.artwork(49)
        row.addWidget(self.next_cover)
        details = QVBoxLayout()
        details.setSpacing(2)
        caption = QLabel("Up next")
        caption.setProperty("secondary", True)
        details.addWidget(caption)
        self.next_title = TrackLabel("No track queued")
        details.addWidget(self.next_title)
        row.addLayout(details, 1)
        row.addWidget(self.button("View queue", self.show_queue))
        next_track.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        next_container = QHBoxLayout()
        next_container.addStretch(1)
        next_container.addWidget(next_track, 5)
        next_container.addStretch(1)
        layout.addLayout(next_container)
        return page

    def build_library(self):
        page, layout = self.panel("Library", ("Import audio", self.import_files))
        controls = QHBoxLayout()
        self.library_search = QLineEdit()
        self.library_search.setPlaceholderText("Search by title")
        self.library_search.setAccessibleName("Search by title")
        self.library_search.setClearButtonEnabled(True)
        self.library_search.textChanged.connect(self.show_library_tracks)
        controls.addWidget(self.library_search, 1)
        self.library_sort = QComboBox()
        self.library_sort.setAccessibleName("Sort library")
        for label, order in (
            ("Import order", "import"),
            ("Title A?Z", "title"),
            ("Title Z?A", "reverse_title"),
            ("Shortest first", "duration"),
            ("Longest first", "reverse_duration"),
        ):
            self.library_sort.addItem(label, order)
        self.library_sort.currentIndexChanged.connect(self.show_library_tracks)
        controls.addWidget(self.library_sort)
        layout.addLayout(controls)
        self.library_list = QListWidget()
        self.library_list.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        layout.addWidget(self.library_list, 1)
        self.library_message = self.label()
        self.library_message.setWordWrap(True)
        layout.addWidget(self.library_message)
        return page

    def build_queue(self):
        page, layout = self.panel("Queue", ("Remove selected", self.remove_selected))
        self.queue_list = QueueList()
        self.queue_list.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self.queue_list.setDefaultDropAction(Qt.DropAction.MoveAction)
        self.queue_list.setDragDropOverwriteMode(False)
        self.queue_list.setDropIndicatorShown(True)
        self.queue_list.reordered.connect(self.update_queue)
        self.queue_list.itemDoubleClicked.connect(
            lambda item: self.player.play_entry(self.entries[item.data(ENTRY)])
        )
        layout.addWidget(self.queue_list, 1)
        self.queue_message = self.label()
        layout.addWidget(self.queue_message)
        return page

    def build_settings(self):
        page, layout = self.panel("Settings")
        title = QLabel("Transitions")
        title.setProperty("heading", True)
        layout.addWidget(title)
        form = QFormLayout()
        self.mode = QComboBox()
        for label, value in (("Adaptive", "adaptive"), ("Crossfade", "crossfade"), ("Off", "off")):
            self.mode.addItem(label, value)
        self.mode.setCurrentIndex(max(0, self.mode.findData(
            self.prefs.value("transitions/mode", "adaptive")
        )))
        form.addRow("Mode", self.mode)
        self.fade_duration = QDoubleSpinBox()
        self.fade_duration.setRange(0.5, 30)
        self.fade_duration.setDecimals(1)
        self.fade_duration.setSingleStep(0.5)
        self.fade_duration.setSuffix(" s")
        self.fade_duration.setValue(self.prefs.value("transitions/crossfade_seconds", 5, type=float))
        form.addRow("Crossfade duration", self.fade_duration)
        self.fade_label = form.labelForField(self.fade_duration)
        self.mode.currentIndexChanged.connect(lambda _: self.apply_settings())
        self.fade_duration.valueChanged.connect(lambda _: self.apply_settings())
        layout.addLayout(form)
        layout.addStretch()
        return page

    def apply_settings(self, persist=True):
        mode, duration = self.mode.currentData(), self.fade_duration.value()
        if persist:
            self.prefs.setValue("transitions/mode", mode)
            self.prefs.setValue("transitions/crossfade_seconds", duration)
            self.prefs.sync()
        self.fade_duration.setVisible(mode == "crossfade")
        self.fade_label.setVisible(mode == "crossfade")
        self.player.settings(mode, duration)

    def build_transport(self):
        bar = QWidget()
        bar.setObjectName("transport")
        outer = QHBoxLayout(bar)
        outer.setContentsMargins(22, 8, 22, 9)
        outer.setSpacing(14)
        item = QWidget()
        item.setMinimumWidth(180)
        item.setMaximumWidth(270)
        item_layout = QHBoxLayout(item)
        item_layout.setContentsMargins(0, 0, 0, 0)
        self.bar_cover = self.artwork(42)
        item_layout.addWidget(self.bar_cover)
        self.bar_title = TrackLabel("Nothing playing")
        item_layout.addWidget(self.bar_title, 1)
        outer.addWidget(item, 1)

        centre = QVBoxLayout()
        centre.setSpacing(2)
        controls = QHBoxLayout()
        controls.setSpacing(10)
        controls.addStretch()
        self.previous_button = self.icon_button("Previous", "previous", lambda: self.player.skip(-1))
        self.play_button = self.icon_button("Play", "play", self.toggle_play, primary=True)
        self.next_button = self.icon_button("Next", "next", lambda: self.player.skip(1))
        for button in (self.previous_button, self.play_button, self.next_button):
            controls.addWidget(button)
        controls.addStretch()
        centre.addLayout(controls)

        timeline = QHBoxLayout()
        self.elapsed = QLabel("0:00")
        self.total = QLabel("0:00")
        self.seek = QSlider(Qt.Orientation.Horizontal)
        self.seek.setAccessibleName("Seek within current track")
        self.seek.setRange(0, 0)
        self.seek.sliderPressed.connect(lambda: setattr(self, "drag_entry", self.player.ident(self.player.displayed)))
        self.seek.sliderReleased.connect(self.seek_release)
        self.seek.actionTriggered.connect(self.seek_step)
        timeline.addWidget(self.elapsed)
        timeline.addWidget(self.seek, 1)
        timeline.addWidget(self.total)
        centre.addLayout(timeline)
        outer.addLayout(centre, 3)

        end = QHBoxLayout()
        end.addStretch()
        end.addWidget(QLabel("Volume"))
        volume = QSlider(Qt.Orientation.Horizontal)
        volume.setAccessibleName("Volume")
        volume.setRange(0, 100)
        volume.setValue(75)
        volume.setFixedWidth(89)
        volume.valueChanged.connect(lambda value: self.player.set_volume(value / 100))
        end.addWidget(volume)
        outer.addLayout(end, 1)
        self.transport_playing = None
        return bar

    @staticmethod
    def label(text="", name=None):
        label = QLabel(text)
        label.setTextFormat(Qt.TextFormat.PlainText)
        if name:
            label.setObjectName(name)
        return label

    def artwork(self, size):
        label = QLabel()
        label.setObjectName("artwork")
        label.setFixedSize(size, size)
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        label.setAccessibleName("Cover artwork")
        label.setText("\u266a")
        return label

    @staticmethod
    def button(text, action):
        button = QPushButton(text)
        button.clicked.connect(action)
        return button

    def icon_button(self, description, icon, action, primary=False):
        button = self.button("", action)
        button.setProperty("transportButton", True)
        button.setFixedSize(42, 42)
        if primary:
            button.setObjectName("play")
        self.assign_icon(button, description, icon, primary)
        return button

    @staticmethod
    def assign_icon(button, description, icon, primary=False):
        button.setIcon(transport_icon(icon, "#f8f7f3" if primary else "#292927"))
        button.setIconSize(QSize(21, 21))
        button.setToolTip(description)
        button.setAccessibleName(description)

    def refresh_library(self, imported_id=None):
        self.library = {song["id"]: song for song in tracks()}
        self.player.set_library(self.library.values(), imported_id)
        self.show_library_tracks()

    def refresh_track_status(self, key):
        label = self.preparation_labels.get(key)
        if label is not None:
            status, detail = self.player.track_status(self.player.catalogue[key])
            label.setText(status)
            label.setToolTip(detail)

    def show_library_tracks(self):
        query = self.library_search.text().strip().casefold()
        songs = [song for song in self.library.values() if query in song["title"].casefold()]
        order = self.library_sort.currentData()
        if order in ("title", "reverse_title"):
            songs.sort(key=lambda song: song["title"].casefold(), reverse=order == "reverse_title")
        elif order in ("duration", "reverse_duration"):
            songs.sort(key=lambda song: song["duration"], reverse=order == "reverse_duration")

        self.preparation_labels.clear()
        self.library_list.clear()
        for song in songs:
            item = QListWidgetItem()
            item.setData(ENTRY, song["id"])
            row = QWidget()
            layout = QHBoxLayout(row)
            layout.setContentsMargins(10, 4, 8, 4)
            layout.addWidget(TrackLabel(song["title"]), 1)
            key = track_key(song)
            status = self.label()
            status.setProperty("secondary", True)
            self.preparation_labels[key] = status
            self.refresh_track_status(key)
            layout.addWidget(status)
            layout.addWidget(QLabel(clock(round(song["duration"] * 1000))))
            menu_button = QToolButton()
            menu_button.setText("\u22ee")
            menu_button.setAccessibleName(f"Actions for {song['title']}")
            menu_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
            menu = QMenu(menu_button)
            add = menu.addAction("Add to end of queue")
            add.triggered.connect(lambda checked=False, track=song: self.add_song(track))
            menu_button.setMenu(menu)
            layout.addWidget(menu_button)
            self.library_list.addItem(item)
            item.setSizeHint(row.sizeHint())
            self.library_list.setItemWidget(item, row)

    def import_files(self):
        if self.import_job:
            return
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Import local audio", "", "Audio (*.mp3 *.wav *.flac *.m4a *.ogg *.aac *.aiff)"
        )
        if paths:
            self.library_message.setText("Importing audio...")
            self.import_job = ImportJob(paths, self)
            self.import_job.imported.connect(self.refresh_library)
            self.import_job.completed.connect(self.import_done)
            self.import_job.finished.connect(self.import_finished)
            self.import_job.start()

    def import_done(self, message):
        self.library_message.setText(message)

    def import_finished(self):
        self.import_job.deleteLater()
        self.import_job = None
        self.finish_close()

    def append_entry(self, track):
        self.entry_number += 1
        entry = dict(track, entry=self.entry_number)
        self.entries[self.entry_number] = entry
        item = QListWidgetItem(track["title"])
        item.setData(ENTRY, self.entry_number)
        item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsDropEnabled)
        self.queue_list.addItem(item)

    def add_song(self, track):
        self.append_entry(track)
        self.update_queue()
        self.library_message.setText(f"Added {track['title']} to the queue.")

    def remove_selected(self):
        item = self.queue_list.currentItem()
        if not item:
            return
        entry = item.data(ENTRY)
        if entry in (self.player.ident(self.player.current), self.player.ident(self.player.committed)):
            self.queue_message.setText("This entry is in use. Switch tracks before removing it.")
            return
        self.queue_list.takeItem(self.queue_list.row(item))
        self.entries.pop(entry)
        self.update_queue()

    def update_queue(self):
        order = [
            self.entries[self.queue_list.item(row).data(ENTRY)]
            for row in range(self.queue_list.count())
        ]
        self.queue_message.clear()
        self.active_entry = None
        self.player.set_queue(order)

    def toggle_play(self):
        selected = self.queue_list.currentItem()
        self.player.toggle(self.entries[selected.data(ENTRY)] if selected else None)

    def seek_release(self):
        if self.drag_entry == self.player.ident(self.player.displayed):
            self.player.seek(self.seek.value())

    def seek_step(self, action):
        if action != QAbstractSlider.SliderAction.SliderMove.value:
            self.player.seek(self.seek.sliderPosition())

    def refresh_playback(self):
        player = self.player
        track = player.displayed
        following = player.following or (player.queue[0] if not track and player.queue else None)
        identity = player.ident(track)
        if self.active_entry != identity:
            self.active_entry = identity
            for row in range(self.queue_list.count()):
                item = self.queue_list.item(row)
                entry = self.entries[item.data(ENTRY)]
                active = entry["entry"] == identity
                item.setText(("\u25b8  " if active else "") + entry["title"])
                font = item.font()
                font.setBold(active)
                item.setFont(font)

        status = player.status
        if not player.queue:
            status = "Add tracks from Library to start listening."
        self.transition_status.setText(status)
        title = track["title"] if track else "Nothing playing"
        artist = player.artist if track else ""
        upcoming = following["title"] if following else "No track queued"
        display = title, artist, upcoming, (track or {}).get("path"), (following or {}).get("path")
        if display != self.display_key:
            self.display_key = display
            self.title.set_full_text(title)
            self.bar_title.set_full_text(title)
            self.artist.set_full_text(artist)
            self.artist.setVisible(bool(artist))
            self.next_title.set_full_text(upcoming)
            self.cover_paths = display[3:]
            self.refresh_covers()

        self.play_button.setEnabled(bool(player.queue))
        self.previous_button.setEnabled(bool(track))
        self.next_button.setEnabled(bool(track and player.neighbour(track, 1)))
        if self.transport_playing != player.wants_play:
            self.transport_playing = player.wants_play
            if player.wants_play:
                self.assign_icon(self.play_button, "Pause", "pause", primary=True)
            else:
                self.assign_icon(self.play_button, "Play", "play", primary=True)
        if not self.seek.isSliderDown():
            self.seek.setRange(0, player.duration)
            self.seek.setValue(player.position)
        self.elapsed.setText(clock(player.position))
        self.total.setText(clock(player.duration))

    def paint_covers(self):
        current, following = self.cover_paths
        for label, path in ((self.cover, current), (self.bar_cover, current), (self.next_cover, following)):
            image = self.cover_cache.get(path)
            if image is None:
                label.setText("\u266a")
            else:
                label.setPixmap(image.scaled(
                    label.size(), Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                ))

    def refresh_covers(self):
        self.paint_covers()
        if self.cover_job or self.closing:
            return
        path = next((path for path in self.cover_paths if path and path not in self.cover_cache), None)
        if path:
            job = QProcess(self)
            self.cover_job = job
            job.finished.connect(lambda *_: self.cover_ready(path, job))
            job.errorOccurred.connect(
                lambda error: self.cover_ready(path, job)
                if error == QProcess.ProcessError.FailedToStart else None
            )
            job.start("ffmpeg", [
                "-nostdin", "-loglevel", "error", "-i", path, "-map", "0:v:disp:attached_pic",
                "-frames:v", "1", "-vf", "scale=604:604:force_original_aspect_ratio=decrease",
                "-threads", "1", "-f", "image2pipe", "-vcodec", "png", "pipe:1",
            ])

    def cover_ready(self, path, job):
        image = QPixmap()
        self.cover_cache[path] = image if image.loadFromData(job.readAllStandardOutput()) else None
        self.cover_job = None
        job.deleteLater()
        self.refresh_covers()
        self.finish_close()

    def finish_close(self):
        if self.closing and not (self.player.job or self.import_job or self.cover_job):
            self.close()

    def closeEvent(self, event):
        self.closing = True
        if self.player.wants_play:
            self.player.toggle()
        self.player.stop_preparation()
        if self.cover_job:
            self.cover_job.kill()
        if self.player.job or self.import_job or self.cover_job:
            event.ignore()
            self.setEnabled(False)
            self.setWindowTitle("BSP5 | Finishing background work")
        else:
            self.player.shutdown()
            event.accept()


STYLE = """
    QWidget { background:#f5f3ee; color:#252523; font-family:'Segoe UI'; font-size:14px; }
    #sidebar, #sidebar QLabel { background:#e9e6df; }
    #brand { font-size:22px; font-weight:700; padding-left:6px; }
    QLabel[heading="true"] { font-size:23px; font-weight:650; }
    QLabel[secondary="true"], #artist, #transitionStatus { color:#66645e; }
    #trackTitle { font-size:39px; font-weight:600; }
    #artist { font-size:16px; }
    #artwork { background:#e5e2db; color:#817e74; font-size:23px; }
    #upNext { border-top:1px solid #dedbd4; }
    #transport { border-top:1px solid #d7d3cc; }
    QPushButton, QToolButton {
        background:transparent; border:1px solid transparent; border-radius:5px; padding:6px 11px;
    }
    QPushButton:hover, QToolButton:hover { background:#e5e2db; }
    QPushButton:focus, QToolButton:focus { border:1px solid #9a968d; }
    QPushButton[nav="true"] { text-align:left; padding:8px 11px; }
    QPushButton[nav="true"]:checked { background:#dbd8d0; font-weight:600; }
    QPushButton[transportButton="true"] { padding:0; border-radius:21px; }
    QPushButton[transportButton="true"]:disabled { background:#e9e7e1; }
    QPushButton#play { background:#282827; color:#f8f7f3; }
    QPushButton#play:hover { background:#41413f; }
    QPushButton#play:disabled { background:#a29f99; }
    QToolButton::menu-indicator { image:none; }
    QListWidget { border:1px solid #dfdcd4; border-radius:5px; }
    QListWidget::item { padding:8px; border-bottom:1px solid #e9e6e0; }
    QListWidget::item:hover { background:#eeebe5; }
    QListWidget::item:selected { background:#dedad1; color:#242321; }
    QComboBox, QDoubleSpinBox { padding:5px 8px; border:1px solid #d4d0c7; border-radius:4px; min-width:135px; }
    QSlider::groove:horizontal { background:#dbd7cf; height:4px; border-radius:2px; }
    QSlider::sub-page:horizontal { background:#77746e; border-radius:2px; }
    QSlider::handle:horizontal { background:#57554f; width:10px; margin:-3px 0; border-radius:5px; }
"""


def launch():
    app = QApplication.instance() or QApplication([])
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    logging.basicConfig(level=logging.INFO)
    if os.getenv("BSP5_AUDIO_DEBUG") == "1":
        for name in ("player", "pcm_playback"):
            logging.getLogger(name).setLevel(logging.DEBUG)
    window = Window()
    window.show()
    return app.exec()
