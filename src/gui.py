"""The BSP5 library, session queue, and Now Playing window."""

import logging
import os
import sqlite3
from random import shuffle
import traceback

from PySide6.QtCore import QProcess, QSettings, QSize, Qt, QThread, Signal
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView, QAbstractSlider, QApplication, QButtonGroup, QComboBox,
    QDialog, QDoubleSpinBox, QFileDialog, QFormLayout, QInputDialog, QHBoxLayout, QLabel, QLineEdit, QListWidget,
    QListWidgetItem, QMainWindow, QMenu, QMessageBox, QPlainTextEdit, QPushButton, QSizePolicy, QSlider,
    QStackedWidget, QToolButton, QVBoxLayout, QWidget,
)

import database
from database import tracks
from importer import import_audio
from link_import import import_links, video_song_details
from library_dialogs import PlaylistPicker, SongInfoDialog, cover_command, cover_pixmap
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
    progress = Signal(str)

    def __init__(self, paths, parent, *, links=False):
        super().__init__(parent)
        self.paths = paths
        self.links = links

    def run(self):
        try:
            if self.links:
                message = import_links(self.paths, self.progress.emit, self.imported.emit,
                                       self.isInterruptionRequested)
            else:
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
        self.player.repeat_queue = True
        self.prefs = preferences if preferences is not None else QSettings("BSP5", "Adaptive Music Player")
        self.library = {}
        self.preparation_labels = {}
        self.library_artist = None
        self.entries = {}
        self.entry_number = 0
        self.active_entry = None
        self.upcoming_key = None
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
        self.pages.addWidget(self.build_import())
        self.pages.addWidget(self.build_playlists())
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
        for index, name in ((0, "Now Playing"), (1, "Library"), (2, "Queue"), (5, "Playlists"),
                            (4, "Import"), (3, "Settings")):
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
        self.artist = QPushButton()
        self.artist.setObjectName("artist")
        self.artist.setCursor(Qt.CursorShape.PointingHandCursor)
        self.artist.clicked.connect(self.open_playing_artist)
        layout.addWidget(self.artist, alignment=Qt.AlignmentFlag.AlignHCenter)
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

    def open_playing_artist(self):
        names = (self.player.displayed or {}).get("artist_names") or [self.artist.text()]
        if names[0]:
            self.open_artist(names[0])

    def open_artist(self, artist):
        self.library_search.setText(artist)
        self.library_artist = artist.casefold()
        self.show_library_tracks()
        self.navigation.button(1).click()

    def library_search_changed(self):
        self.library_artist = None
        self.show_library_tracks()

    def show_import(self):
        self.navigation.button(4).click()

    def matching_tracks(self, text):
        query = text.strip().casefold()
        return [song for song in self.library.values() if any(
            query in (song.get(field) or "").casefold()
            for field in ("title", "artist", "release_title")
        )]

    def build_library(self):
        page, layout = self.panel("Library", ("Import songs", self.show_import))
        controls = QHBoxLayout()
        self.library_search = QLineEdit()
        self.library_search.setPlaceholderText("Search song, artist or release")
        self.library_search.setAccessibleName("Search song, artist or release")
        self.library_search.setClearButtonEnabled(True)
        self.library_search.textChanged.connect(self.library_search_changed)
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
        self.favorites_filter = self.button("Favorites", self.show_library_tracks)
        self.favorites_filter.setCheckable(True)
        controls.addWidget(self.favorites_filter)
        layout.addLayout(controls)
        self.library_list = QListWidget()
        self.library_list.setObjectName("libraryTracks")
        self.library_list.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        layout.addWidget(self.library_list, 1)
        self.library_message = self.label()
        self.library_message.setWordWrap(True)
        layout.addWidget(self.library_message)
        return page

    def build_import(self):
        page, layout = self.panel("Import")
        layout.addWidget(self.label("Audio files"))
        self.import_files_button = self.button("Choose audio files", self.import_files)
        layout.addWidget(self.import_files_button, alignment=Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(self.label("YouTube links"))
        self.import_links_input = QPlainTextEdit()
        self.import_links_input.setAccessibleName("YouTube links")
        self.import_links_input.setPlaceholderText("Paste one YouTube video link per line")
        self.import_links_input.textChanged.connect(self.update_import_buttons)
        layout.addWidget(self.import_links_input, 1)
        self.import_links_button = self.button("Import YouTube links", self.import_video_links)
        layout.addWidget(self.import_links_button, alignment=Qt.AlignmentFlag.AlignLeft)
        self.import_status = QPlainTextEdit()
        self.import_status.setReadOnly(True)
        self.import_status.setAccessibleName("Import status")
        self.import_status.hide()
        layout.addWidget(self.import_status, 1)
        self.update_import_buttons()
        return page

    def build_queue(self):
        page, layout = self.panel("Queue", ("Remove selected", self.remove_selected))
        self.queue_list = QueueList()
        self.queue_list.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self.queue_list.setDefaultDropAction(Qt.DropAction.MoveAction)
        self.queue_list.setDragDropOverwriteMode(False)
        self.queue_list.setDropIndicatorShown(True)
        self.queue_list.reordered.connect(self.update_queue)
        self.queue_list.itemClicked.connect(self.play_queue_item_if_idle)
        self.queue_list.itemDoubleClicked.connect(self.play_queue_item)
        self.shuffle_button = self.button("Shuffle", self.toggle_shuffle)
        self.shuffle_button.setCheckable(True)
        controls = QHBoxLayout()
        controls.addWidget(self.shuffle_button)
        controls.addWidget(self.button("Save queue as playlist", self.save_queue_playlist))
        controls.addStretch()
        layout.addLayout(controls)
        layout.addWidget(self.queue_list, 3)
        layout.addWidget(self.label("Up next"))
        self.upcoming_list = QListWidget()
        self.upcoming_list.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        layout.addWidget(self.upcoming_list, 2)
        self.queue_message = self.label()
        layout.addWidget(self.queue_message)
        return page

    def build_playlists(self):
        page, layout = self.panel("Playlists", ("New playlist", self.new_playlist))
        self.playlist_choice = QComboBox()
        self.playlist_choice.setAccessibleName("Playlist")
        self.playlist_choice.currentIndexChanged.connect(self.show_playlist)
        layout.addWidget(self.playlist_choice)
        actions = QHBoxLayout()
        self.playlist_actions = [
            self.button("Add songs", self.pick_playlist_songs),
            self.button("Play playlist", self.play_playlist),
            self.button("Remove selected song", self.remove_playlist_song),
            self.button("Delete playlist", self.delete_selected_playlist),
        ]
        for button in self.playlist_actions:
            actions.addWidget(button)
        actions.addStretch()
        layout.addLayout(actions)
        self.playlist_list = QListWidget()
        layout.addWidget(self.playlist_list, 1)
        self.playlist_message = self.label()
        layout.addWidget(self.playlist_message)
        return page

    def refresh_playlists(self, playlist_id=None):
        playlist_id = playlist_id if playlist_id is not None else self.playlist_choice.currentData()
        self.playlist_choice.blockSignals(True)
        self.playlist_choice.clear()
        for ident, name in database.list_playlists():
            self.playlist_choice.addItem(name, ident)
        self.playlist_choice.setCurrentIndex(max(0, self.playlist_choice.findData(playlist_id)))
        self.playlist_choice.blockSignals(False)
        self.show_playlist()

    def show_playlist(self):
        ident = self.playlist_choice.currentData()
        self.playlist_list.clear()
        self.playlist_message.clear()
        for button in self.playlist_actions:
            button.setEnabled(ident is not None)
        if ident is not None:
            for position, track_id in database.playlist_items(ident):
                track = self.library.get(track_id)
                if track:
                    item = QListWidgetItem(track["title"])
                    item.setData(ENTRY, position)
                    self.playlist_list.addItem(item)
            if self.playlist_list.count() == 0:
                self.playlist_message.setText("This playlist is empty. Choose Add songs to fill it.")
        else:
            self.playlist_message.setText("Create a playlist to get started.")

    def new_playlist(self):
        self.name_playlist(())

    def save_queue_playlist(self):
        track_ids = [entry["id"] for entry in self.queue_entries()]
        if track_ids:
            self.name_playlist(track_ids)
        else:
            self.queue_message.setText("Add a song to the queue first.")

    def name_playlist(self, track_ids):
        name, accepted = QInputDialog.getText(self, "New playlist", "Playlist name")
        if not accepted:
            return
        try:
            ident = database.create_playlist(name, track_ids)
        except (ValueError, sqlite3.Error) as error:
            QMessageBox.warning(self, "Could not save playlist", str(error))
            return
        self.refresh_playlists(ident)
        self.navigation.button(5).click()

    def pick_playlist_songs(self):
        dialog = PlaylistPicker(self.playlist_choice.currentData(), self.library.values(), self)
        dialog.exec()
        self.show_playlist()

    def play_playlist(self):
        track_ids = [track_id for _, track_id in database.playlist_items(self.playlist_choice.currentData())]
        songs = [self.library[track_id] for track_id in track_ids if track_id in self.library]
        if not songs:
            return
        first = self.replace_queue(songs, songs[0]["id"])
        self.player.play_entry(first)
        self.navigation.button(0).click()

    def remove_playlist_song(self):
        item = self.playlist_list.currentItem()
        if item:
            database.remove_playlist_item(self.playlist_choice.currentData(), item.data(ENTRY))
            self.show_playlist()

    def delete_selected_playlist(self):
        if QMessageBox.question(self, "Delete playlist", "Delete this saved playlist?") == QMessageBox.StandardButton.Yes:
            database.delete_playlist(self.playlist_choice.currentData())
            self.refresh_playlists()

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
        songs = tracks()
        for song in songs:
            if song.get("youtube_id") and not song.get("artist_hint") and not song.get("metadata_edited"):
                title, artist = video_song_details({
                    ("track" if song.get("artist") else "title"): song["title"]
                })
                song["title"] = title or song["title"]
                if artist and not song.get("artist"):
                    song["artist"] = artist
                    song["artist_names"] = [artist]
        self.library = {song["id"]: song for song in songs}
        self.player.set_library(self.library.values(), imported_id)
        for entry in self.entries.values():
            current = self.library.get(entry["id"])
            if current and current["fingerprint"] == entry["fingerprint"]:
                for key in ("title", "artist", "artist_names", "cover_path", "metadata_edited"):
                    entry[key] = current[key]
        self.active_entry = None
        self.refresh_playback()
        self.show_library_tracks()
        self.refresh_playlists()

    def refresh_track_status(self, key):
        label = self.preparation_labels.get(key)
        if label is not None:
            status, detail = self.player.track_status(self.player.catalogue[key])
            label.setText(status)
            label.setToolTip(detail)

    def visible_tracks(self):
        if self.library_artist is None:
            songs = self.matching_tracks(self.library_search.text())
        else:
            songs = [song for song in self.library.values() if any(
                name.casefold() == self.library_artist for name in song.get("artist_names", [])
            )]
        if self.favorites_filter.isChecked():
            songs = [song for song in songs if song["favorite"]]
        order = self.library_sort.currentData()
        if order in ("title", "reverse_title"):
            songs.sort(key=lambda song: song["title"].casefold(), reverse=order == "reverse_title")
        elif order in ("duration", "reverse_duration"):
            songs.sort(key=lambda song: song["duration"], reverse=order == "reverse_duration")

        return songs

    def show_library_tracks(self):
        songs = self.visible_tracks()
        self.preparation_labels.clear()
        self.library_list.clear()
        for song in songs:
            item = QListWidgetItem()
            item.setData(ENTRY, song["id"])
            row = QWidget()
            layout = QHBoxLayout(row)
            layout.setContentsMargins(12, 4, 10, 4)
            layout.setSpacing(10)
            details = QWidget()
            detail_layout = QVBoxLayout(details)
            detail_layout.setContentsMargins(0, 0, 0, 0)
            detail_layout.setSpacing(2)
            title_button = QPushButton(song["title"])
            title_button.setProperty("songTitle", True)
            title_button.setCursor(Qt.CursorShape.PointingHandCursor)
            title_button.setToolTip(song["title"])
            title_button.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            title_button.setMinimumHeight(title_button.fontMetrics().height() + 6)
            title_button.clicked.connect(lambda checked=False, track=song: self.play_library_track(track))
            detail_layout.addWidget(title_button)
            byline = QHBoxLayout()
            byline.setSpacing(5)
            for name in song.get("artist_names", []):
                artist = QPushButton(name)
                artist.setProperty("artistLink", True)
                artist.setMinimumHeight(artist.fontMetrics().height() + 4)
                artist.setCursor(Qt.CursorShape.PointingHandCursor)
                artist.clicked.connect(lambda checked=False, name=name: self.open_artist(name))
                byline.addWidget(artist)
            release = " · ".join(detail for detail in (
                song.get("release_title"), (song.get("release_date") or "")[:4]
            ) if detail)
            if release:
                label = TrackLabel(release)
                label.setProperty("secondary", True)
                byline.addWidget(label, 1)
            else:
                byline.addStretch()
            if song.get("artist_names") or release:
                detail_layout.addLayout(byline)
            layout.addWidget(details, 1)
            key = track_key(song)
            status = self.label()
            status.setProperty("secondary", True)
            self.preparation_labels[key] = status
            self.refresh_track_status(key)
            status.setMinimumWidth(status.fontMetrics().horizontalAdvance("Preparing") + 4)
            status.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            layout.addWidget(status)
            duration = QLabel(clock(round(song["duration"] * 1000)))
            duration.setMinimumWidth(duration.fontMetrics().horizontalAdvance("000:00") + 4)
            duration.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            layout.addWidget(duration)
            favorite = self.button("♥" if song["favorite"] else "♡",
                                   lambda checked=False, track=song: self.toggle_favorite(track))
            favorite.setAccessibleName(f'{"Unfavorite" if song["favorite"] else "Favorite"} {song["title"]}')
            favorite.setProperty("libraryAction", True)
            favorite.setFixedSize(32, 32)
            layout.addWidget(favorite, 0, Qt.AlignmentFlag.AlignVCenter)
            menu_button = QToolButton()
            menu_button.setProperty("libraryAction", True)
            menu_button.setFixedSize(32, 32)
            menu_button.setText("\u22ee")
            menu_button.setAccessibleName(f"Actions for {song['title']}")
            menu_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
            menu = QMenu(menu_button)
            info = menu.addAction("Song info")
            info.triggered.connect(lambda checked=False, track=song: self.show_song_info(track))
            add = menu.addAction("Add to end of queue")
            add.triggered.connect(lambda checked=False, track=song: self.add_song(track))
            play_next = menu.addAction("Play next")
            play_next.triggered.connect(lambda checked=False, track=song: self.add_song(track, next_up=True))
            menu_button.setMenu(menu)
            layout.addWidget(menu_button, 0, Qt.AlignmentFlag.AlignVCenter)
            row.ensurePolished()
            item.setSizeHint(layout.sizeHint())
            self.library_list.addItem(item)
            self.library_list.setItemWidget(item, row)

    def show_song_info(self, track):
        latest = dict(track, analysis=database.track_analysis(track["id"]))
        status = self.player.track_status(track)
        dialog = SongInfoDialog(latest, status, clock(round(track["duration"] * 1000)), self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.refresh_library()

    def toggle_favorite(self, track):
        database.set_favorite(track["id"], not track["favorite"])
        track["favorite"] = not track["favorite"]
        self.show_library_tracks()

    def import_files(self):
        if self.import_job:
            return
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Import local audio", "", "Audio (*.mp3 *.wav *.flac *.m4a *.ogg *.aac *.aiff)"
        )
        if paths:
            self.start_import(paths)

    def import_video_links(self):
        if self.import_job:
            return
        links = [line.strip() for line in self.import_links_input.toPlainText().splitlines() if line.strip()]
        if links:
            self.start_import(links, links=True)

    def update_import_buttons(self):
        idle = self.import_job is None
        self.import_files_button.setEnabled(idle)
        self.import_links_button.setEnabled(idle and bool(self.import_links_input.toPlainText().strip()))

    def start_import(self, paths, *, links=False):
        self.import_status.show()
        self.import_status.setPlainText("Importing audio…")
        self.import_job = ImportJob(paths, self, links=links)
        self.import_job.imported.connect(self.refresh_library)
        self.import_job.completed.connect(self.import_done)
        self.import_job.progress.connect(self.import_status.setPlainText)
        self.import_job.finished.connect(self.import_finished)
        self.update_import_buttons()
        self.import_job.start()

    def import_done(self, message):
        self.import_status.setPlainText(message)

    def import_finished(self):
        self.import_job.deleteLater()
        self.import_job = None
        self.update_import_buttons()
        self.finish_close()

    def append_entry(self, track, row=None):
        self.entry_number += 1
        entry = dict(track, entry=self.entry_number)
        self.entries[self.entry_number] = entry
        item = QListWidgetItem(track["title"])
        item.setData(ENTRY, self.entry_number)
        item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsDropEnabled)
        if row is None:
            self.queue_list.addItem(item)
        else:
            self.queue_list.insertItem(row, item)
        return entry

    def add_song(self, track, *, next_up=False):
        anchor = self.player.ident(self.player.committed or self.player.displayed)
        entry = self.append_entry(track, self.row_after(anchor) if next_up else None)
        self.update_queue(play_next=entry if next_up else None)
        message = f"Up next: {track['title']}" if next_up else f"Added {track['title']} to the end of the queue."
        self.library_message.setText(message)

    def row_after(self, entry):
        for row in range(self.queue_list.count()):
            if self.queue_list.item(row).data(ENTRY) == entry:
                return row + 1
        return 0

    def start_library_queue(self, track):
        songs = self.visible_tracks()
        if not any(song["id"] == track["id"] for song in songs):
            return False
        self.player.play_entry(self.replace_queue(songs, track["id"]))
        return True

    def replace_queue(self, songs, selected_id):
        self.queue_list.clear()
        self.entries.clear()
        selected = None
        for song in songs:
            entry = self.append_entry(song)
            if selected is None and song["id"] == selected_id:
                selected = entry
        self.update_queue(reshuffle=True, anchor=selected)
        return selected

    def play_library_track(self, track):
        if not self.player.current or self.player.finished:
            self.start_library_queue(track)
            return
        current = self.player.displayed
        entry = self.append_entry(track, self.row_after(current["entry"]))
        self.update_queue(play_next=entry, anchor=current)
        self.player.play_entry(entry)

    def play_queue_item_if_idle(self, item):
        if self.player.current is None or self.player.finished:
            self.play_queue_item(item)

    def play_queue_item(self, item):
        track = self.entries[item.data(ENTRY)]
        if (self.player.current is None or self.player.finished) and self.start_library_queue(track):
            return
        if self.player.ident(self.player.displayed) != track["entry"] or not self.player.wants_play:
            self.player.play_entry(track)

    def toggle_shuffle(self, enabled):
        mode = QAbstractItemView.DragDropMode.InternalMove if not enabled else QAbstractItemView.DragDropMode.NoDragDrop
        self.queue_list.setDragDropMode(mode)
        self.update_queue(reshuffle=enabled)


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

    def queue_entries(self):
        return [
            self.entries[self.queue_list.item(row).data(ENTRY)]
            for row in range(self.queue_list.count())
        ]

    def update_queue(self, *, reshuffle=False, play_next=None, anchor=None):
        order = self.queue_entries()
        if self.shuffle_button.isChecked():
            anchor = anchor or self.player.committed or self.player.displayed
            anchor_id = self.player.ident(anchor)
            if reshuffle:
                shuffle(order)
                if anchor_id in self.entries:
                    order.remove(self.entries[anchor_id])
                    order.insert(0, self.entries[anchor_id])
            else:
                previous = [entry["entry"] for entry in self.player.queue if entry["entry"] in self.entries]
                existing = set(previous)
                order = [self.entries[entry] for entry in previous] + [
                    entry for entry in order if entry["entry"] not in existing
                ]
            if play_next:
                order.remove(play_next)
                after = next((index + 1 for index, entry in enumerate(order)
                              if entry["entry"] == anchor_id), 0)
                order.insert(after, play_next)
        self.queue_message.clear()
        self.active_entry = None
        self.player.set_queue(order)

    def refresh_upcoming(self):
        player = self.player
        track = player.displayed
        next_track = player.following if track else (player.queue[0] if player.queue else None)
        upcoming = []
        for _ in range(10):
            if next_track is None:
                if player.repeat_queue and len(player.queue) == 1:
                    next_track = player.queue[0]
                else:
                    break
            upcoming.append(next_track["title"])
            next_track = player.neighbour(next_track, 1)
        key = tuple(upcoming)
        if key != self.upcoming_key:
            self.upcoming_key = key
            self.upcoming_list.clear()
            self.upcoming_list.addItems(upcoming)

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
        self.refresh_upcoming()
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
        artist = (track.get("artist") or ("" if track.get("metadata_edited") else player.artist)) if track else ""
        upcoming = following["title"] if following else "No track queued"
        display = (title, artist, upcoming,
                   self.cover_source(track), self.cover_source(following))
        if display != self.display_key:
            self.display_key = display
            self.title.set_full_text(title)
            self.bar_title.set_full_text(title)
            self.artist.setText(artist)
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

    def cover_source(self, track):
        if not track:
            return None
        cover = track.get("cover_path")
        if cover and cover not in self.cover_cache:
            image = cover_pixmap(track)
            self.cover_cache[cover] = None if image.isNull() else image
        return cover if self.cover_cache.get(cover) is not None else track["path"]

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
            job.start("ffmpeg", cover_command(path))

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
        if self.import_job:
            self.import_job.requestInterruption()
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
    QPushButton[artistLink="true"] { color:#66645e; padding:0 2px; }
    QPushButton[artistLink="true"]:hover, QPushButton#artist:hover { text-decoration:underline; }
    #artwork { background:#e5e2db; color:#817e74; font-size:23px; }
    #upNext { border-top:1px solid #dedbd4; }
    #transport { border-top:1px solid #d7d3cc; }
    QPushButton, QToolButton {
        background:transparent; border:1px solid transparent; border-radius:5px; padding:6px 11px;
    }
    QPushButton:hover, QToolButton:hover { background:#e5e2db; }
    QPushButton:focus, QToolButton:focus { border:1px solid #9a968d; }
    QPushButton[songTitle="true"] { text-align:left; padding:0 3px; font-weight:600; }
    QPushButton[songTitle="true"]:focus { border-color:transparent; color:#385b56; }
    QPushButton[songTitle="true"]:hover { background:transparent; text-decoration:underline; }
    QPushButton[libraryAction="true"], QToolButton[libraryAction="true"] { padding:0; font-size:17px; }
    QPushButton[libraryAction="true"]:disabled, QToolButton[libraryAction="true"]:disabled { color:#8a8882; }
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
    QListWidget#libraryTracks::item { padding:0; }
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
