"""The BSP5 library, session queue, and Now Playing window."""

import logging
import os
import sqlite3
from random import shuffle
import traceback

from PySide6.QtCore import QRect, QRectF, QBuffer, QIODevice, QProcess, QSettings, QSize, Qt, QThread, Signal
from PySide6.QtGui import QColor, QIcon, QIconEngine, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView, QAbstractSlider, QApplication, QButtonGroup, QComboBox,
    QDialog, QDoubleSpinBox, QFileDialog, QFormLayout, QInputDialog, QHBoxLayout, QLabel, QLineEdit, QListWidget,
    QListWidgetItem, QMainWindow, QMenu, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QSizePolicy, QSlider,
    QStackedWidget, QToolButton, QVBoxLayout, QWidget,
)

import database
from database import tracks
from importer import import_audio
from link_import import import_links, video_id, video_song_details
from library_dialogs import PlaylistPicker, SongInfoDialog, cover_command, cover_pixmap
from player import Player, track_key

log = logging.getLogger(__name__)
FAVORITES = 0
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
    elif name == "shuffle":
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for start, finish in ((7, 17), (17, 7)):
            path = QPainterPath()
            path.moveTo(3, start)
            path.cubicTo(10, start, 13, finish, 20, finish)
            painter.drawPath(path)
            painter.drawLine(17, finish - 3, 20, finish)
            painter.drawLine(17, finish + 3, 20, finish)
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


class SidebarIcon(QIconEngine):
    def __init__(self, page):
        super().__init__()
        self.page = page

    def clone(self):
        return SidebarIcon(self.page)

    def pixmap(self, size, mode, state):
        return self.scaledPixmap(size, mode, state, 1.0)

    def scaledPixmap(self, size, mode, state, scale):
        image = QPixmap(size * scale)
        image.fill(Qt.GlobalColor.transparent)
        image.setDevicePixelRatio(scale)
        painter = QPainter(image)
        self.paint(painter, QRect(0, 0, size.width(), size.height()), mode, state)
        painter.end()
        return image

    def paint(self, painter, rect, mode, state):
        painter.save()
        painter.translate(rect.x(), rect.y())
        painter.scale(rect.width() / 20, rect.height() / 20)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor("#6e536a"), 1.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        path = QPainterPath()
        if self.page == 0:
            painter.drawEllipse(2, 2, 16, 16)
            path.moveTo(8, 6)
            path.lineTo(14, 10)
            path.lineTo(8, 14)
            path.closeSubpath()
        elif self.page == 1:
            painter.drawRoundedRect(3, 5, 14, 12, 2, 2)
            painter.drawLine(5, 2, 15, 2)
            path.moveTo(8, 13)
            path.lineTo(8, 9)
            path.lineTo(13, 8)
            path.lineTo(13, 12)
            painter.drawEllipse(6, 12, 2, 2)
            painter.drawEllipse(11, 11, 2, 2)
        elif self.page == 2:
            for y in (5, 10, 15):
                painter.drawLine(7, y, 17, y)
                painter.drawPoint(3, y)
        elif self.page == 5:
            for x in (3, 11):
                for y in (3, 11):
                    painter.drawRoundedRect(x, y, 6, 6, 1, 1)
        elif self.page == 4:
            painter.drawLine(10, 2, 10, 12)
            path.moveTo(6, 8)
            path.lineTo(10, 12)
            path.lineTo(14, 8)
            painter.drawLine(3, 16, 17, 16)
        else:
            for x, y in ((5, 7), (10, 13), (15, 9)):
                painter.drawLine(x, 3, x, y - 2)
                painter.drawLine(x, y + 2, x, 17)
                painter.drawEllipse(x - 2, y - 2, 4, 4)
        painter.drawPath(path)
        painter.restore()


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


class LinkedTrackLabel(TrackLabel):
    activated = Signal()

    def __init__(self, text=""):
        super().__init__(text)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def update_text(self):
        if self.objectName() != "artwork":
            super().update_text()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.position().toPoint()):
            self.activated.emit()
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            self.activated.emit()
        else:
            super().keyPressEvent(event)


class MenuCombo(QComboBox):
    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor("#514f48"), 1.6))
        x, y = self.width() - 15, self.height() // 2
        painter.drawLine(x - 4, y - 2, x, y + 2)
        painter.drawLine(x, y + 2, x + 4, y - 2)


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
                ids = import_audio(self.paths, self.progress.emit, self.imported.emit)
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
        self.queue_order = []
        self.queue_view_key = None
        self.playback_source = None
        self.playlist_id = None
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
        self.player.queue_wrapped.connect(self.finish_queue_cycle)
        self.player.preparation_finished.connect(self.finish_close)
        self.player.track_preparation_changed.connect(self.refresh_track_status)
        self.refresh_library()
        self.update_queue()
        self.apply_settings(persist=False)

    def build_sidebar(self):
        sidebar = QWidget()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(180)
        layout = QVBoxLayout(sidebar)
        layout.setContentsMargins(13, 25, 13, 20)
        layout.setSpacing(4)
        brand = QLabel("BSP5")
        brand.setObjectName("brand")
        layout.addWidget(brand)
        layout.addSpacing(19)
        self.navigation = QButtonGroup(self)
        for index, name in ((0, "Now Playing"), (1, "Library"), (2, "Queue"), (5, "Playlists"),
                            (4, "Import"), (3, "Settings")):
            button = QPushButton(name)
            button.setProperty("nav", True)
            button.setIcon(QIcon(SidebarIcon(index)))
            button.setIconSize(QSize(20, 20))
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.setCheckable(True)
            self.navigation.addButton(button, index)
            layout.addWidget(button)
        self.navigation.button(0).setChecked(True)
        self.navigation.idClicked.connect(lambda index: self.pages.setCurrentIndex(index))
        layout.addStretch()
        return sidebar

    def panel(self, title, action=None):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(30, 24, 30, 18)
        layout.setSpacing(14)
        header = QHBoxLayout()
        heading = QLabel(title)
        heading.setTextFormat(Qt.TextFormat.PlainText)
        heading.setProperty("heading", True)
        header.addWidget(heading, 1)
        if action:
            label, function = action
            button = self.button(label, function)
            button.setProperty("primaryAction", True)
            header.addWidget(button)
        layout.addLayout(header)
        return widget, layout

    def show_queue(self):
        self.navigation.button(2).click()

    def build_now_playing(self):
        page, layout = self.panel("Now Playing", ("Queue", self.show_queue))
        layout.addStretch(1)
        self.cover = self.artwork(112, linked=True)
        artwork = ArtworkFrame(self.cover, self.paint_covers)
        layout.addWidget(artwork, 8, alignment=Qt.AlignmentFlag.AlignHCenter)
        self.title = LinkedTrackLabel("Nothing playing")
        self.title.activated.connect(self.open_playback_source)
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
        self.library_search.setMinimumHeight(34)
        self.library_search.setPlaceholderText("Search song, artist or release")
        self.library_search.setAccessibleName("Search song, artist or release")
        self.library_search.setClearButtonEnabled(True)
        self.library_search.textChanged.connect(self.library_search_changed)
        controls.addWidget(self.library_search, 1)
        self.library_sort = MenuCombo()
        self.library_sort.setAccessibleName("Sort library")
        for label, order in (
            ("Import order", "import"),
            ("Title A–Z", "title"),
            ("Title Z–A", "reverse_title"),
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
        local, local_layout = self.import_card("Audio files")
        local_row = QHBoxLayout()
        description = self.label("Select files from your computer.")
        description.setProperty("secondary", True)
        description.setWordWrap(True)
        local_row.addWidget(description, 1)
        self.import_files_button = self.button("Choose files…", self.import_files)
        self.import_files_button.setAccessibleName("Choose audio files")
        local_row.addWidget(self.import_files_button)
        local_layout.addLayout(local_row)
        layout.addWidget(local)
        youtube, youtube_layout = self.import_card("YouTube links")
        self.import_links_input = QPlainTextEdit()
        self.import_links_input.setAccessibleName("YouTube links")
        self.import_links_input.setPlaceholderText("Paste one video link per line")
        self.import_links_input.setFixedHeight(95)
        self.import_links_input.textChanged.connect(self.update_import_buttons)
        youtube_layout.addWidget(self.import_links_input)
        self.import_links_button = self.button("Import YouTube links", self.import_video_links)
        self.import_links_button.setProperty("primaryAction", True)
        youtube_layout.addWidget(self.import_links_button, alignment=Qt.AlignmentFlag.AlignRight)
        layout.addWidget(youtube)

        batch, batch_layout = self.import_card("Import progress")
        self.import_progress = QProgressBar()
        self.import_progress.setAccessibleName("Songs imported")
        batch_layout.addWidget(self.import_progress)
        self.import_status = self.label()
        self.import_status.setWordWrap(True)
        self.import_status.setAccessibleName("Import status")
        batch_layout.addWidget(self.import_status)
        batch.hide()
        self.import_batch = batch
        layout.addWidget(batch)
        layout.addStretch()
        self.update_import_buttons()
        return page

    def import_card(self, heading):
        card = QWidget()
        card.setProperty("importCard", True)
        card.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(19, 17, 19, 17)
        label = self.label(heading)
        label.setProperty("sectionHeading", True)
        layout.addWidget(label)
        return card, layout

    def build_queue(self):
        page, layout = self.panel("Queue", ("Remove selected", self.remove_selected))
        self.queue_list = QueueList()
        self.queue_list.setObjectName("libraryTracks")
        self.queue_list.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self.queue_list.setDefaultDropAction(Qt.DropAction.MoveAction)
        self.queue_list.setDragDropOverwriteMode(False)
        self.queue_list.setDropIndicatorShown(True)
        self.queue_list.reordered.connect(self.reorder_upcoming)
        self.queue_list.itemActivated.connect(lambda item: self.play_queue_entry(item.data(ENTRY)))
        layout.addWidget(self.queue_list, 1)
        self.queue_message = self.label()
        layout.addWidget(self.queue_message)
        return page

    def build_playlists(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        self.playlist_pages = QStackedWidget()
        browse, browse_layout = self.panel("Playlists", ("New playlist", self.new_playlist))
        self.playlist_cards = QListWidget()
        self.playlist_cards.setObjectName("playlistCards")
        self.playlist_cards.setViewMode(QListWidget.ViewMode.IconMode)
        self.playlist_cards.setMovement(QListWidget.Movement.Static)
        self.playlist_cards.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.playlist_cards.setIconSize(QSize(150, 150))
        self.playlist_cards.setGridSize(QSize(174, 193))
        self.playlist_cards.setCursor(Qt.CursorShape.PointingHandCursor)
        self.playlist_cards.setWordWrap(True)
        self.playlist_cards.itemClicked.connect(lambda item: self.open_playlist(item.data(ENTRY)))
        self.playlist_cards.itemActivated.connect(lambda item: self.open_playlist(item.data(ENTRY)))
        browse_layout.addWidget(self.playlist_cards, 1)
        self.playlist_pages.addWidget(browse)

        detail = QWidget()
        detail_layout = QVBoxLayout(detail)
        detail_layout.setContentsMargins(30, 24, 30, 18)
        detail_layout.setSpacing(16)
        title_row = QHBoxLayout()
        self.playlist_back = self.button("←", lambda: self.refresh_playlists(browse=True))
        self.playlist_back.setObjectName("playlistBack")
        self.playlist_back.setFixedSize(38, 38)
        self.playlist_back.setAccessibleName("All playlists")
        self.playlist_back.setToolTip("All playlists")
        title_row.addWidget(self.playlist_back)
        self.playlist_title = self.label()
        self.playlist_title.setProperty("heading", True)
        title_row.addWidget(self.playlist_title, 1)
        detail_layout.addLayout(title_row)
        header = QHBoxLayout()
        header.setSpacing(16)
        self.playlist_artwork = self.artwork(104)
        header.addWidget(self.playlist_artwork)
        summary = QVBoxLayout()
        summary.setAlignment(Qt.AlignmentFlag.AlignVCenter)
        actions = QHBoxLayout()
        self.playlist_message = self.label()
        self.playlist_message.setWordWrap(True)
        summary.addWidget(self.playlist_message)
        self.playlist_message.setProperty("secondary", True)
        self.playlist_play = self.button("Play playlist", self.play_playlist)
        self.playlist_play.setProperty("primaryAction", True)
        actions.addWidget(self.playlist_play)
        self.playlist_add = self.button("Add songs", self.pick_playlist_songs)
        actions.addWidget(self.playlist_add)
        self.playlist_library = self.button("Browse Library", lambda: self.navigation.button(1).click())
        actions.addWidget(self.playlist_library)
        options = QToolButton()
        options.setText("⋮")
        options.setAccessibleName("Playlist options")
        options.setProperty("actionButton", True)
        options.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(options)
        menu.addAction("Change cover…", self.change_playlist_cover)
        self.playlist_remove_action = menu.addAction("Remove selected song", self.remove_playlist_song)
        self.playlist_delete_action = menu.addAction("Delete playlist", self.delete_selected_playlist)
        options.setMenu(menu)
        actions.addWidget(options)
        actions.addStretch()
        summary.addLayout(actions)
        header.addLayout(summary, 1)
        detail_layout.addLayout(header)
        self.playlist_list = QListWidget()
        self.playlist_list.setObjectName("libraryTracks")
        self.playlist_list.currentItemChanged.connect(
            lambda item, _: self.playlist_remove_action.setEnabled(item is not None)
        )
        detail_layout.addWidget(self.playlist_list, 1)
        self.playlist_empty_space = QWidget()
        self.playlist_empty_space.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        detail_layout.addWidget(self.playlist_empty_space, 1)
        self.playlist_pages.addWidget(detail)
        layout.addWidget(self.playlist_pages, 1)
        return page

    def playlist_picture(self, ident, cover, size, scale):
        pixel_size = round(size * scale)
        image = QPixmap()
        if cover and image.loadFromData(cover):
            source = image.scaled(pixel_size, pixel_size, Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                                  Qt.TransformationMode.SmoothTransformation)
        else:
            source = QPixmap()
        image = QPixmap(pixel_size, pixel_size)
        image.setDevicePixelRatio(scale)
        image.fill(Qt.GlobalColor.transparent)
        painter = QPainter(image)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        clip = QPainterPath()
        clip.addRoundedRect(QRectF(0, 0, size, size), 12, 12)
        painter.setClipPath(clip)
        bounds = QRectF(0, 0, size, size)
        painter.fillRect(bounds, QColor("#eadde8" if ident == FAVORITES else "#e6e2d9"))
        if not source.isNull():
            source.setDevicePixelRatio(scale)
            width, height = source.deviceIndependentSize().toTuple()
            painter.drawPixmap(round((size - width) / 2), round((size - height) / 2), source)
            painter.end()
            return image
        painter.setPen(QColor("#817e74"))
        font = painter.font()
        font.setPixelSize(size // 3)
        painter.setFont(font)
        if ident == FAVORITES:
            painter.translate(size / 2, size / 2)
            painter.scale(size / 3, size / 3)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#674363"))
            heart = QPainterPath()
            heart.moveTo(0, -0.22)
            heart.cubicTo(-0.45, -0.72, -0.91, -0.02, 0, 0.53)
            heart.cubicTo(0.91, -0.02, 0.45, -0.72, 0, -0.22)
            painter.drawPath(heart)
        else:
            painter.drawText(bounds, Qt.AlignmentFlag.AlignCenter, "♪")
        painter.end()
        return image

    def refresh_playlists(self, *, browse=False):
        self.playlists = {FAVORITES: ("Favorites", self.prefs.value("playlists/favorites_cover"))}
        self.playlists.update({ident: (name, cover)
                               for ident, name, cover in database.list_playlists()})
        self.playlist_cards.clear()
        for ident, (name, cover) in self.playlists.items():
            icon = QIcon()
            for scale in {1.0, self.playlist_cards.devicePixelRatioF(), 2.0}:
                icon.addPixmap(self.playlist_picture(ident, cover, 150, scale))
            item = QListWidgetItem(icon, name)
            item.setToolTip(name)
            item.setData(ENTRY, ident)
            self.playlist_cards.addItem(item)
        if browse or self.playlist_id not in self.playlists:
            self.playlist_id = None
            self.playlist_pages.setCurrentIndex(0)
        else:
            self.show_playlist()

    def open_playlist(self, ident):
        if ident in self.playlists:
            self.playlist_id = ident
            self.show_playlist()

    def playlist_tracks(self):
        if self.playlist_id == FAVORITES:
            return [(song["id"], song) for song in self.library.values() if song["favorite"]]
        return [(position, self.library[ident])
                for position, ident in database.playlist_items(self.playlist_id)
                if ident in self.library]

    def show_playlist(self):
        ident = self.playlist_id
        if ident is None:
            return
        name, cover = self.playlists[ident]
        self.playlist_title.setText(name)
        self.playlist_artwork.setPixmap(self.playlist_picture(
            ident, cover, 104, self.playlist_artwork.devicePixelRatioF()
        ))
        songs = self.playlist_tracks()
        count = len(songs)
        message = f"{count} song" + ("" if count == 1 else "s")
        if not count:
            message = ("Favorite songs in Library to see them here." if ident == FAVORITES
                       else "Add songs from your Library.")
        self.playlist_message.setText(message)
        self.playlist_play.setVisible(bool(count))
        self.playlist_add.setVisible(ident != FAVORITES)
        self.playlist_library.setVisible(ident == FAVORITES and not count)
        self.playlist_remove_action.setVisible(ident != FAVORITES)
        self.playlist_delete_action.setVisible(ident != FAVORITES)
        self.playlist_remove_action.setEnabled(False)
        self.clear_song_rows(self.playlist_list)
        for position, song in songs:
            self.add_song_row(self.playlist_list, position, song,
                              lambda position=position: self.play_playlist(position))
        self.playlist_list.setVisible(bool(count))
        self.playlist_empty_space.setVisible(not count)
        self.playlist_pages.setCurrentIndex(1)

    def new_playlist(self):
        name, accepted = QInputDialog.getText(self, "New playlist", "Playlist name")
        if not accepted:
            return
        try:
            self.playlist_id = database.create_playlist(name)
        except (ValueError, sqlite3.Error) as error:
            QMessageBox.warning(self, "Could not save playlist", str(error))
            return
        self.refresh_playlists()

    def pick_playlist_songs(self):
        if self.playlist_id not in (None, FAVORITES):
            PlaylistPicker(self.playlist_id, self.library.values(), self).exec()
            self.show_playlist()

    def play_playlist(self, position=None):
        songs = self.playlist_tracks()
        if songs:
            index = next((index for index, (key, _) in enumerate(songs) if key == position), 0)
            self.playback_source = self.playlist_id
            first = self.replace_queue([song for _, song in songs], index)
            self.player.play_entry(first)

    def remove_playlist_song(self):
        item = self.playlist_list.currentItem()
        if item and self.playlist_id not in (None, FAVORITES):
            database.remove_playlist_item(self.playlist_id, item.data(ENTRY))
            self.show_playlist()

    def change_playlist_cover(self):
        path, _ = QFileDialog.getOpenFileName(self, "Choose playlist cover", "",
                                             "Images (*.png *.jpg *.jpeg *.webp *.bmp)")
        if not path:
            return
        image = QPixmap(path)
        if image.isNull():
            QMessageBox.warning(self, "Could not open cover", "Choose a readable image file.")
            return
        data = QBuffer()
        data.open(QIODevice.OpenModeFlag.WriteOnly)
        image = image.scaled(512, 512, Qt.AspectRatioMode.KeepAspectRatio,
                             Qt.TransformationMode.SmoothTransformation)
        if not image.save(data, "PNG"):
            QMessageBox.warning(self, "Could not save cover", "BSP5 could not save this image.")
            return
        if self.playlist_id == FAVORITES:
            self.prefs.setValue("playlists/favorites_cover", data.data())
            self.prefs.sync()
        else:
            database.set_playlist_cover(self.playlist_id, bytes(data.data()))
        self.refresh_playlists()

    def delete_selected_playlist(self):
        if self.playlist_id not in (None, FAVORITES) and QMessageBox.question(
            self, "Delete playlist", "Delete this saved playlist?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        ) == QMessageBox.StandardButton.Yes:
            database.delete_playlist(self.playlist_id)
            self.refresh_playlists(browse=True)

    def build_settings(self):
        page, layout = self.panel("Settings")
        title = QLabel("Transitions")
        title.setProperty("heading", True)
        layout.addWidget(title)
        form = QFormLayout()
        mode_picker = QWidget()
        mode_picker.setObjectName("transitionMode")
        mode_picker.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        mode_picker.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        mode_layout = QHBoxLayout(mode_picker)
        mode_layout.setContentsMargins(3, 3, 3, 3)
        mode_layout.setSpacing(2)
        self.transition_modes = QButtonGroup(mode_picker)
        self.mode_buttons = {}
        for label, value in (("Adaptive", "adaptive"), ("Crossfade", "crossfade"), ("Off", "off")):
            button = QPushButton(label)
            button.setProperty("transitionChoice", True)
            button.setCheckable(True)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            self.transition_modes.addButton(button)
            self.mode_buttons[value] = button
            mode_layout.addWidget(button)
        saved = self.prefs.value("transitions/mode", "adaptive")
        self.mode_buttons.get(saved, self.mode_buttons["adaptive"]).setChecked(True)
        form.addRow("Mode", mode_picker)
        self.fade_duration = QDoubleSpinBox()
        self.fade_duration.setRange(0.5, 30)
        self.fade_duration.setDecimals(1)
        self.fade_duration.setSingleStep(0.5)
        self.fade_duration.setSuffix(" s")
        self.fade_duration.setValue(self.prefs.value("transitions/crossfade_seconds", 5, type=float))
        form.addRow("Crossfade duration", self.fade_duration)
        self.fade_label = form.labelForField(self.fade_duration)
        self.transition_modes.buttonClicked.connect(lambda _: self.apply_settings())
        self.fade_duration.valueChanged.connect(lambda _: self.apply_settings())
        layout.addLayout(form)
        layout.addStretch()
        return page

    def apply_settings(self, persist=True):
        mode = next(value for value, button in self.mode_buttons.items() if button.isChecked())
        duration = self.fade_duration.value()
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
        item.setObjectName("transportTrack")
        item.setMinimumWidth(180)
        item.setMaximumWidth(270)
        item_layout = QHBoxLayout(item)
        item_layout.setContentsMargins(0, 0, 0, 0)
        self.bar_cover = self.artwork(42, linked=True)
        item_layout.addWidget(self.bar_cover)
        self.bar_title = LinkedTrackLabel("Nothing playing")
        self.bar_title.activated.connect(self.open_playback_source)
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
        self.shuffle_button = self.icon_button("Shuffle", "shuffle", self.toggle_shuffle)
        self.shuffle_button.setCheckable(True)
        self.shuffle_button.toggled.connect(lambda checked: self.shuffle_button.setToolTip(
            "Shuffle on" if checked else "Shuffle off"
        ))
        for button in (self.shuffle_button, self.previous_button, self.play_button, self.next_button):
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

    def artwork(self, size, linked=False):
        label = LinkedTrackLabel() if linked else QLabel()
        if linked:
            label.activated.connect(self.open_playback_source)
        label.setObjectName("artwork")
        label.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        label.setFixedSize(size, size)
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        label.setAccessibleName("Cover artwork")
        label.setText("\u266a")
        return label

    @staticmethod
    def button(text, action):
        button = QPushButton(text)
        button.setProperty("actionButton", True)
        button.setCursor(Qt.CursorShape.PointingHandCursor)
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
                for key in ("title", "artist", "artist_names", "cover_path", "metadata_edited",
                            "release_title", "release_date", "favorite"):
                    entry[key] = current[key]
        self.queue_view_key = None
        self.refresh_playback()
        self.show_library_tracks()
        self.refresh_playlists()

    def refresh_track_status(self, key):
        track = self.player.catalogue.get(key)
        if track:
            status, detail = self.player.track_status(track)
            for view in self.preparation_labels.values():
                for label in view.get(key, ()):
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

    def clear_song_rows(self, view):
        self.preparation_labels[view] = {}
        view.clear()

    def show_library_tracks(self):
        self.clear_song_rows(self.library_list)
        for song in self.visible_tracks():
            self.add_song_row(self.library_list, song["id"], song,
                              lambda song=song: self.play_library_track(song), actions=True)

    def add_song_row(self, view, ident, song, play, *, actions=False):
        item = QListWidgetItem()
        item.setData(ENTRY, ident)
        item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsDropEnabled)
        row = QWidget()
        row.setProperty("songRow", True)
        layout = QHBoxLayout(row)
        layout.setContentsMargins(10, 6, 10, 6)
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
        title_button.clicked.connect(lambda: play())
        detail_layout.addWidget(title_button)
        byline = QHBoxLayout()
        byline.setSpacing(0)
        byline.setContentsMargins(3, 0, 0, 0)
        names = song.get("artist_names", [])
        for index, name in enumerate(names):
            artist = QPushButton(name)
            artist.setProperty("artistLink", True)
            artist.setMinimumHeight(artist.fontMetrics().height() + 4)
            artist.setCursor(Qt.CursorShape.PointingHandCursor)
            artist.clicked.connect(lambda checked=False, name=name: self.open_artist(name))
            byline.addWidget(artist)
            if index < len(names) - 1:
                byline.addWidget(self.label(", "))
        release = " · ".join(detail for detail in (
            song.get("release_title"), (song.get("release_date") or "")[:4]
        ) if detail)
        if release:
            label = TrackLabel(release)
            label.setProperty("secondary", True)
            if names:
                byline.addWidget(self.label(" · "))
            byline.addWidget(label, 1)
        else:
            byline.addStretch()
        if song.get("artist_names") or release:
            detail_layout.addLayout(byline)
        layout.addWidget(details, 1)
        key = track_key(song)
        status = self.label()
        status.setProperty("secondary", True)
        self.preparation_labels[view].setdefault(key, []).append(status)
        state, detail = self.player.track_status(song)
        status.setText(state)
        status.setToolTip(detail)
        status.setMinimumWidth(status.fontMetrics().horizontalAdvance("Preparing") + 4)
        status.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(status)
        duration = QLabel(clock(round(song["duration"] * 1000)))
        duration.setMinimumWidth(duration.fontMetrics().horizontalAdvance("000:00") + 4)
        duration.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(duration)
        if actions:
            self.add_library_actions(layout, song)
        row.ensurePolished()
        item.setSizeHint(layout.sizeHint())
        view.addItem(item)
        view.setItemWidget(item, row)

    def add_library_actions(self, layout, song):
        favorite = self.button("♥" if song["favorite"] else "♡",
                               lambda: self.toggle_favorite(song))
        favorite.setProperty("actionButton", False)
        favorite.setAccessibleName(f'{"Unfavorite" if song["favorite"] else "Favorite"} {song["title"]}')
        favorite.setProperty("libraryAction", True)
        favorite.setFixedSize(32, 32)
        layout.addWidget(favorite, 0, Qt.AlignmentFlag.AlignVCenter)
        menu_button = QToolButton()
        menu_button.setProperty("libraryAction", True)
        menu_button.setFixedSize(32, 32)
        menu_button.setText("⋮")
        menu_button.setAccessibleName(f"Actions for {song['title']}")
        menu_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(menu_button)
        menu.addAction("Song info", lambda: self.show_song_info(song))
        menu.addAction("Add to queue", lambda: self.add_song(song))
        menu.addAction("Play next", lambda: self.add_song(song, next_up=True))
        menu.addSeparator()
        menu.addAction("Delete from Library…", lambda: self.delete_library_track(song))
        menu_button.setMenu(menu)
        layout.addWidget(menu_button, 0, Qt.AlignmentFlag.AlignVCenter)

    def delete_library_track(self, song):
        if QMessageBox.question(
            self, "Delete song", f"Delete “{song['title']}” from Library and its playlists?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        ) != QMessageBox.StandardButton.Yes:
            return
        try:
            database.delete_track(song["id"])
        except sqlite3.Error as error:
            QMessageBox.warning(self, "Could not delete song", str(error))
            return
        removed = {key for key, entry in self.entries.items() if entry["id"] == song["id"]}
        playing = self.player.wants_play
        current = self.player.current
        committed = self.player.committed
        replacement = None
        if current and current["id"] == song["id"]:
            order = self.player.queue
            start = next((index + 1 for index, entry in enumerate(order) if entry is current), 0)
            replacement = next((entry for entry in order[start:] + order[:start]
                                if entry["entry"] not in removed), None)
            self.player.clear_playback()
        elif self.player.ident(committed) in removed:
            self.player.play_entry(current, position=self.player.active.position, autoplay=playing)
        for key in removed:
            del self.entries[key]
        self.queue_order = [key for key in self.queue_order if key not in removed]
        self.update_queue()
        if replacement:
            self.player.play_entry(replacement, autoplay=playing)
        self.refresh_library()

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
        self.refresh_playlists()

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
        if links:
            unique = {}
            for path in paths:
                try:
                    key = video_id(path)
                except ValueError:
                    key = path
                unique.setdefault(key, path)
            paths = list(unique.values())
        self.import_batch.show()
        self.import_progress.setRange(0, len(paths))
        self.import_progress.setValue(0)
        self.import_progress.setFormat("%v of %m songs imported")
        self.import_status.setText("Importing audio…")
        self.import_job = ImportJob(paths, self, links=links)
        self.import_job.imported.connect(self.song_imported)
        self.import_job.completed.connect(self.import_done)
        self.import_job.progress.connect(self.import_status.setText)
        self.import_job.finished.connect(self.import_finished)
        self.update_import_buttons()
        self.import_job.start()

    def song_imported(self, track_id):
        self.import_progress.setValue(self.import_progress.value() + 1)
        self.refresh_library(track_id)

    def import_done(self, message):
        self.import_status.setText(message)

    def import_finished(self):
        self.import_job.deleteLater()
        self.import_job = None
        self.update_import_buttons()
        self.finish_close()

    def new_queue_entry(self, track, *, queued_once=False):
        self.entry_number += 1
        entry = dict(track, entry=self.entry_number, queued_once=queued_once,
                     source=None if queued_once else self.playback_source)
        self.entries[self.entry_number] = entry
        return entry

    def insert_queued_entry(self, entry, order, anchor, *, next_up=False):
        if anchor not in order:
            order.append(entry)
            return
        index = order.index(anchor) + 1
        if not next_up:
            while index < len(order) and self.entries[order[index]]["queued_once"]:
                index += 1
        order.insert(index, entry)

    def add_song(self, track, *, next_up=False):
        entry = self.new_queue_entry(track, queued_once=True)
        anchor = self.player.ident(self.player.committed or self.player.displayed)
        self.insert_queued_entry(entry["entry"], self.queue_order, anchor, next_up=next_up)
        order = [song["entry"] for song in self.player.queue]
        self.insert_queued_entry(entry["entry"], order, anchor, next_up=next_up)
        self.update_queue(order=order)
        message = f"Up next: {track['title']}" if next_up else f"Queued {track['title']}."
        self.library_message.setText(message)
        return entry

    def replace_queue(self, songs, selected_index):
        self.entries.clear()
        order = [self.new_queue_entry(song) for song in songs]
        self.queue_order = [entry["entry"] for entry in order]
        selected = order[selected_index]
        self.update_queue(reshuffle=True, anchor=selected["entry"])
        return selected

    def play_library_track(self, track):
        if self.player.current and not self.player.finished:
            self.player.play_entry(self.add_song(track, next_up=True))
            return
        songs = self.visible_tracks()
        selected = next((index for index, song in enumerate(songs) if song["id"] == track["id"]), None)
        if selected is not None:
            self.playback_source = None
            self.player.play_entry(self.replace_queue(songs, selected))

    def open_playback_source(self):
        track = self.player.displayed
        if not track:
            return
        if self.pages.currentIndex() != 0:
            self.navigation.button(0).click()
            return
        source = track.get("source")
        if source in self.playlists:
            self.open_playlist(source)
            self.navigation.button(5).click()
            for row, (_, song) in enumerate(self.playlist_tracks()):
                if song["id"] == track["id"]:
                    self.playlist_list.scrollToItem(self.playlist_list.item(row))
                    break
        else:
            self.navigation.button(1).click()
            if track["id"] not in {song["id"] for song in self.visible_tracks()}:
                self.favorites_filter.setChecked(False)
                self.library_artist = None
                self.library_search.clear()
                self.show_library_tracks()
            for row in range(self.library_list.count()):
                item = self.library_list.item(row)
                if item.data(ENTRY) == track["id"]:
                    self.library_list.scrollToItem(item)
                    break

    def play_queue_entry(self, ident):
        if ident in self.entries:
            self.player.play_entry(self.entries[ident])

    def spent_queue_additions(self, anchor):
        spent = []
        for song in self.player.queue:
            ident = song["entry"]
            if ident == anchor:
                return spent
            if song["queued_once"] and ident in self.entries:
                spent.append(ident)
        return []

    def toggle_shuffle(self, enabled):
        mode = (QAbstractItemView.DragDropMode.NoDragDrop if enabled
                else QAbstractItemView.DragDropMode.InternalMove)
        self.queue_list.setDragDropMode(mode)
        if enabled:
            self.update_queue(reshuffle=True)
        else:
            anchor = self.player.ident(self.player.committed or self.player.displayed)
            spent = self.spent_queue_additions(anchor)
            self.queue_order = [ident for ident in self.queue_order if ident not in spent]
            if spent:
                index = self.queue_order.index(anchor)
                self.queue_order[index:index] = spent
            self.update_queue()

    def remove_selected(self):
        item = self.queue_list.currentItem()
        if not item:
            return
        ident = item.data(ENTRY)
        if ident == self.player.ident(self.player.committed):
            self.queue_message.setText("This song is already transitioning in. Try again after the transition.")
            return
        self.entries.pop(ident, None)
        self.queue_order.remove(ident)
        self.update_queue()

    def update_queue(self, *, reshuffle=False, anchor=None, order=None):
        if order is None:
            if not self.shuffle_button.isChecked() or reshuffle:
                order = self.queue_order.copy()
            else:
                order = [song["entry"] for song in self.player.queue if song["entry"] in self.entries]
        if reshuffle and self.shuffle_button.isChecked():
            anchor = anchor or self.player.ident(self.player.committed or self.player.displayed)
            spent = self.spent_queue_additions(anchor)
            pending = [ident for ident in order
                       if self.entries[ident]["queued_once"] and ident != anchor and ident not in spent]
            order = [ident for ident in order if ident != anchor and not self.entries[ident]["queued_once"]]
            shuffle(order)
            order = spent + ([anchor] if anchor in self.entries else []) + pending + order
        self.queue_view_key = None
        self.player.set_queue([self.entries[ident] for ident in order])

    def finish_queue_cycle(self):
        expired = {ident for ident, song in self.entries.items() if song["queued_once"]}
        if expired:
            self.queue_order = [ident for ident in self.queue_order if ident not in expired]
            order = [song["entry"] for song in self.player.queue if song["entry"] not in expired]
            for ident in expired:
                del self.entries[ident]
            self.update_queue(order=order)

    def upcoming_tracks(self):
        active = self.player.ident(self.player.displayed)
        order = self.player.queue
        start = next((index + 1 for index, song in enumerate(order) if song["entry"] == active), 0)
        return order[start:]

    def reorder_upcoming(self):
        original = self.upcoming_tracks()
        if any(song is self.player.committed for song in original):
            self.queue_view_key = None
            self.refresh_upcoming()
            return
        keys = [self.queue_list.item(index).data(ENTRY) for index in range(self.queue_list.count())]
        if len(keys) != len(original) or set(keys) != {song["entry"] for song in original}:
            self.queue_view_key = None
            self.refresh_upcoming()
            return
        prefix = self.queue_order[:len(self.queue_order) - len(original)]
        self.queue_order = prefix + keys
        self.update_queue()

    def refresh_upcoming(self):
        upcoming = self.upcoming_tracks()
        key = tuple(song["entry"] for song in upcoming)
        if key != self.queue_view_key:
            self.queue_view_key = key
            self.clear_song_rows(self.queue_list)
            for song in upcoming:
                ident = song["entry"]
                self.add_song_row(self.queue_list, ident, song,
                                  lambda ident=ident: self.play_queue_entry(ident))
            self.queue_message.setText("" if upcoming else "No more songs before this queue ends.")

    def toggle_play(self):
        selected = self.queue_list.currentItem()
        self.player.toggle(self.entries.get(selected.data(ENTRY)) if selected else None)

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
        for link in (self.bar_cover, self.bar_title, self.cover, self.title):
            link.setEnabled(bool(track))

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
        self.shuffle_button.setEnabled(bool(player.queue))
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
    QWidget { background:#f5f3ee; color:#282722; font-family:'Segoe UI'; font-size:14px; }
    #sidebar { background:#e9e6df; border-right:1px solid #ddd9d0; }
    #brand { background:transparent; font-size:25px; font-weight:700; padding-left:9px; }
    QLabel[heading="true"] { font-size:31px; font-weight:700; }
    QLabel[secondary="true"], #artist, #transitionStatus { color:#6b685e; }
    #trackTitle { font-size:39px; font-weight:700; }
    #artist { font-size:16px; }
    #artwork { background:#e5e2db; color:#817e74; font-size:23px; border-radius:10px; }
    #upNext { border-top:1px solid #e3ded4; }
    #transport { background:#eeebe4; border-top:1px solid #ded9cf; }
    #transport QLabel, #transport QSlider, #transportTrack { background:transparent; }
    #transport #artwork { background:#e5e2db; }
    QLineEdit, QPlainTextEdit {
        background:#fbf9f5; border:1px solid #dedad0; border-radius:9px; padding:6px 10px;
        selection-background-color:#eadde8; selection-color:#4b3149;
    }
    QLineEdit:focus, QPlainTextEdit:focus { border-color:#a4789e; }
    QPushButton, QToolButton {
        background:transparent; border:1px solid transparent; border-radius:8px; padding:6px 11px;
    }
    QPushButton:hover, QToolButton:hover { background:#e9e5db; }
    QPushButton:focus, QToolButton:focus, QComboBox:focus { border:1px solid #a4789e; }
    QPushButton[artistLink="true"] { color:#6b685e; padding:0; border:0; }
    QPushButton[artistLink="true"]:hover, QPushButton#artist:hover { text-decoration:underline; }
    QPushButton[songTitle="true"] { text-align:left; padding:0 3px; font-weight:600; }
    QPushButton[songTitle="true"]:focus { color:#633f5f; }
    QPushButton[songTitle="true"]:hover { background:transparent; text-decoration:underline; }
    QWidget[songRow="true"], QWidget[songRow="true"] QWidget { background:transparent; }
    QPushButton[libraryAction="true"], QToolButton[libraryAction="true"] { padding:0; font-size:17px; }
    QPushButton[actionButton="true"], QToolButton[actionButton="true"] {
        background:#eae6dd; padding:7px 12px; font-weight:600;
    }
    QPushButton[actionButton="true"]:hover, QToolButton[actionButton="true"]:hover {
        background:#e1dccf;
    }
    QPushButton[primaryAction="true"] { background:#eadde8; color:#593b55; }
    QPushButton[primaryAction="true"]:hover { background:#e0cddd; }
    QPushButton[actionButton="true"]:checked { background:#eadde8; color:#593b55; }
    QPushButton[actionButton="true"]:disabled { background:#efede7; color:#827f75; }
    QPushButton[nav="true"] { text-align:left; padding:8px 10px; }
    QPushButton[nav="true"]:checked { background:#eadde8; color:#593b55; font-weight:600; }
    QPushButton[transportButton="true"] { padding:0; border-radius:21px; }
    QPushButton[transportButton="true"]:checked { background:#eadde8; border-color:#b89ab3; }
    QPushButton[transportButton="true"]:disabled { color:#98958b; }
    #transport QPushButton#play { background:#674363; color:#f8f7f3; }
    #transport QPushButton#play:hover { background:#785274; }
    #transport QPushButton#play:disabled { background:#a5a298; }
    #transitionMode { background:#ebe6de; border-radius:9px; }
    QPushButton[transitionChoice="true"] { padding:5px 13px; border-radius:7px; }
    QPushButton[transitionChoice="true"]:hover { background:#f3eef1; }
    QPushButton[transitionChoice="true"]:checked { background:#674363; color:#fff9fc; font-weight:600; }
    QToolButton::menu-indicator { image:none; }
    QListWidget { border:0; background:#faf8f3; border-radius:10px; }
    QListWidget::item { padding:8px; border-bottom:1px solid #eae6de; }
    QListWidget::item:hover { background:#eeebe3; }
    QListWidget#libraryTracks::item { padding:0; }
    QListWidget::item:selected { background:#eadde8; color:#593b55; }
    QComboBox, QDoubleSpinBox { padding:6px 9px; border:1px solid transparent; border-radius:8px; }
    QComboBox { padding-right:29px; min-width:105px; background:#eae6dd; }
    QComboBox:hover { background:#e1dccf; }
    QComboBox::drop-down { border:0; width:27px; }
    QComboBox::down-arrow { image:none; }
    QMenu, QComboBox QAbstractItemView { background:#fbf9f5; padding:4px; border:1px solid #dedad0; }
    QMenu::item { padding:6px 22px 6px 13px; border-radius:5px; }
    QMenu::item:selected, QComboBox QAbstractItemView::item:selected {
        background:#eadde8; color:#593b55;
    }
    #playlistBack { padding:0; font-size:22px; }
    #playlistCards { background:transparent; }
    #playlistCards::item { border:1px solid transparent; border-radius:12px; padding:6px; }
    #playlistCards::item:hover, #playlistCards::item:selected {
        background:#ece3eb; border-color:#e2d2df; color:#593b55;
    }
    QWidget[importCard="true"] { background:#faf8f3; border:1px solid #e7e2d8; border-radius:14px; }
    QWidget[importCard="true"] QLabel { background:transparent; }
    QLabel[sectionHeading="true"] { font-size:18px; font-weight:700; }
    QProgressBar { border:0; border-radius:6px; background:#eeebe4; text-align:center; min-height:24px; }
    QProgressBar::chunk { background:#d7bbd2; border-radius:6px; }
    QSlider::groove:horizontal { background:#dcd8ce; height:4px; border-radius:2px; }
    QSlider::sub-page:horizontal { background:#9a7595; border-radius:2px; }
    QSlider::handle:horizontal { background:#785274; width:10px; margin:-3px 0; border-radius:5px; }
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
