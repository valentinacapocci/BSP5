"""Dialogs for editing track metadata and adding songs to playlists."""

from pathlib import Path
from statistics import median
import json
import math
import sqlite3

from PySide6.QtCore import QProcess, Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QDialog, QDialogButtonBox, QFormLayout, QHBoxLayout, QLabel, QLineEdit,
    QListWidget, QListWidgetItem, QPlainTextEdit, QPushButton, QVBoxLayout, QWidget,
)

import database


def cover_command(path):
    return [
        "-nostdin", "-loglevel", "error", "-i", path, "-map", "0:v:disp:attached_pic",
        "-frames:v", "1", "-vf", "scale=604:604:force_original_aspect_ratio=decrease",
        "-threads", "1", "-f", "image2pipe", "-vcodec", "png", "pipe:1",
    ]


def cover_pixmap(track):
    path = track.get("cover_path")
    return QPixmap(path) if path and Path(path).is_file() else QPixmap()


def estimated_bpm(analysis):
    try:
        beats = json.loads(analysis or "{}").get("beats", [])
        intervals = [b - a for a, b in zip(beats, beats[1:]) if math.isfinite(b - a) and b > a]
    except (AttributeError, ValueError, TypeError):
        return "Unavailable"
    return f"{60 / median(intervals):.1f}" if len(intervals) >= 4 else "Unavailable"


class SongInfoDialog(QDialog):
    def __init__(self, track, status, duration, parent=None):
        super().__init__(parent)
        self.track_id = track["id"]
        self.setWindowTitle("Song info")
        self.resize(520, 510)
        layout = QVBoxLayout(self)
        self.artwork = QLabel("♪")
        self.artwork.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.artwork.setFixedSize(144, 144)
        self.artwork.setObjectName("artwork")
        layout.addWidget(self.artwork, alignment=Qt.AlignmentFlag.AlignHCenter)
        self.cover_job = None
        image = cover_pixmap(track)
        if image.isNull():
            self.cover_job = QProcess(self)
            self.cover_job.finished.connect(self.embedded_cover_ready)
            self.finished.connect(self.stop_cover)
            self.cover_job.start("ffmpeg", cover_command(track["path"]))
        else:
            self.show_cover(image)

        self.title = QLineEdit(track["title"])
        self.artists = QPlainTextEdit("\n".join(track.get("artist_names", [])))
        self.artists.setPlaceholderText("One artist per line")
        self.artists.setFixedHeight(68)
        self.release = QLineEdit(track.get("release_title") or "")
        self.date = QLineEdit(track.get("release_date") or "")
        self.date.setPlaceholderText("YYYY or YYYY-MM-DD")
        self.original_values = self.values()
        form = QFormLayout()
        form.addRow("&Title", self.title)
        form.addRow("&Artists", self.artists)
        form.addRow("Al&bum or single", self.release)
        form.addRow("&Release date", self.date)
        form.addRow("Duration", self.text_label(duration))
        form.addRow("Estimated BPM", self.text_label(estimated_bpm(track.get("analysis"))))
        status_label = self.text_label(status[0])
        status_label.setToolTip(status[1])
        form.addRow("Adaptive mix", status_label)
        video_id = track.get("youtube_id")
        if video_id:
            address = f"https://www.youtube.com/watch?v={video_id}"
            source = self.text_label(address)
            source.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            form.addRow("Source link", source)
        layout.addLayout(form)

        self.message = self.text_label("")
        self.message.setWordWrap(True)
        layout.addWidget(self.message)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.save)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    @staticmethod
    def text_label(value):
        label = QLabel(value)
        label.setTextFormat(Qt.TextFormat.PlainText)
        return label

    def show_cover(self, image):
        if not image.isNull():
            self.artwork.setPixmap(image.scaled(
                self.artwork.size(), Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            ))

    def embedded_cover_ready(self):
        image = QPixmap()
        image.loadFromData(self.cover_job.readAllStandardOutput())
        self.show_cover(image)

    def stop_cover(self):
        if self.cover_job and self.cover_job.state() != QProcess.ProcessState.NotRunning:
            self.cover_job.kill()
            self.cover_job.waitForFinished(1000)

    def values(self):
        return (self.title.text().strip(),
                [line.strip() for line in self.artists.toPlainText().splitlines() if line.strip()],
                self.release.text().strip(), self.date.text().strip())

    def save(self):
        values = self.values()
        if values == self.original_values:
            self.reject()
            return
        try:
            database.edit_track(self.track_id, *values)
        except (ValueError, sqlite3.Error) as error:
            self.message.setText(str(error))
            return
        self.accept()


class PlaylistPicker(QDialog):
    def __init__(self, playlist_id, songs, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Add songs")
        self.resize(640, 540)
        self.playlist_id = playlist_id
        self.added = {track_id for _, track_id in database.playlist_items(playlist_id)}
        self.rows = []
        layout = QVBoxLayout(self)
        search = QLineEdit()
        search.setPlaceholderText("Search your library")
        search.setAccessibleName("Search your library")
        search.setClearButtonEnabled(True)
        search.textChanged.connect(self.filter_rows)
        layout.addWidget(search)
        self.list = QListWidget()
        layout.addWidget(self.list, 1)
        self.message = SongInfoDialog.text_label("")
        layout.addWidget(self.message)
        for song in sorted(songs, key=lambda track: track["title"].casefold()):
            title = song["title"]
            artist = song.get("artist")
            row = QWidget()
            row_layout = QHBoxLayout(row)
            row_layout.addWidget(SongInfoDialog.text_label(f"{title} — {artist}" if artist else title), 1)
            button = QPushButton()
            self.update_button(button, song)
            button.clicked.connect(lambda checked=False, track=song, control=button: self.add(track, control))
            row_layout.addWidget(button)
            item = QListWidgetItem()
            item.setSizeHint(row.sizeHint())
            self.list.addItem(item)
            self.list.setItemWidget(item, row)
            self.rows.append((item, " ".join((title, artist or "", song.get("release_title") or "")).casefold()))
        done = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        done.rejected.connect(self.accept)
        layout.addWidget(done)

    def filter_rows(self, text):
        query = text.strip().casefold()
        for item, terms in self.rows:
            item.setHidden(query not in terms)

    def update_button(self, button, song):
        already_added = song["id"] in self.added
        button.setText("✓" if already_added else "+")
        button.setAccessibleName(f"Already added: {song['title']}" if already_added else f"Add {song['title']}")
        button.setEnabled(not already_added)

    def add(self, song, button):
        try:
            database.add_playlist_track(self.playlist_id, song["id"])
        except sqlite3.Error as error:
            self.message.setText(str(error))
            return
        self.message.clear()
        self.added.add(song["id"])
        self.update_button(button, song)
