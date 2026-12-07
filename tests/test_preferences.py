"""Exercise session queue and playback preferences with isolated storage."""

from contextlib import ExitStack
import os
import sqlite3
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from threading import Event
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

from PySide6.QtCore import QModelIndex, QSettings
from PySide6.QtWidgets import QApplication, QMessageBox, QPushButton

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import database
import gui
from analyzer import PreparationCancelled
from player import track_key


class Preferences(unittest.TestCase):
    def test_queue_and_preferences_across_window_sessions(self):
        with patch.dict(os.environ, {"QT_QPA_PLATFORM": "offscreen"}):
            app = QApplication.instance() or QApplication([])
        self.assertIsNotNone(app)

        with ExitStack() as stack:
            folder = Path(stack.enter_context(TemporaryDirectory()))
            stack.enter_context(patch.multiple(
                database, DATA=folder, CACHE=folder / "cache",
                OUTPUT=folder / "output", DB=folder / "music.db",
            ))
            stack.enter_context(patch.object(
                gui, "QSettings", side_effect=AssertionError("Native settings are forbidden in tests"),
            ))
            title = "A very long song title " * 15
            a = database.put_track("a.wav", title, "a", 10)
            b = database.put_track("b.wav", "B", "b", 8)
            library = database.tracks()
            path = str(folder / "preferences.ini")

            def open_window():
                window = gui.Window(QSettings(path, QSettings.Format.IniFormat))
                window.player.clock.stop()
                window.cover_cache.update({track["path"]: None for track in library})
                stack.callback(window.close)
                return window

            first = open_window()
            self.assertTrue(first.mode_buttons["adaptive"].isChecked())
            first.mode_buttons["crossfade"].click()
            first.fade_duration.setValue(3.5)
            for song_id in (a, a, b):
                first.add_song(first.library[song_id])
            model = first.queue_list.model()
            self.assertTrue(model.moveRows(QModelIndex(), 2, 1, QModelIndex(), 1))
            first.queue_list.reordered.emit()
            order = list(first.player.queue)
            self.assertEqual([entry["id"] for entry in order], [a, b, a])
            self.assertEqual(len({entry["entry"] for entry in order}), 3)
            first.navigation.button(1).click()
            first.library_sort.setCurrentIndex(first.library_sort.findData("duration"))
            self.assertEqual(first.library_list.item(0).data(gui.ENTRY), b)
            first.library_sort.setCurrentIndex(first.library_sort.findData("title"))
            self.assertEqual(first.library_list.item(0).data(gui.ENTRY), a)
            first.library_search.setText("VERY LONG")
            self.assertEqual(first.library_list.count(), 1)
            self.assertEqual(first.library_list.item(0).data(gui.ENTRY), a)
            first.library_search.setText("missing")
            self.assertEqual(first.library_list.count(), 0)
            self.assertEqual(first.player.queue, order)
            first.library_search.clear()
            first.navigation.button(0).click()
            first.show()
            first.resize(760, 500)
            app.processEvents()
            self.assertEqual((first.width(), first.height()), (760, 500))
            for control in (first.cover, first.next_title, first.previous_button, first.play_button,
                            first.next_button, first.seek):
                bounds = control.rect().translated(control.mapTo(first, control.rect().topLeft()))
                self.assertTrue(control.isVisible())
                self.assertTrue(first.rect().contains(bounds), control.objectName())
            with patch("pcm_playback.Deck.load"):
                first.player.play_entry(order[0], autoplay=False)
                self.assertEqual(first.title.toolTip(), title)
                with patch.object(first.player.active, "seek") as seek:
                    first.player.seek(1000)
                    seek.assert_called_once_with(1000)
                for step, index in ((1, 1), (1, 2), (-1, 1), (-1, 0)):
                    first.player.skip(step)
                    self.assertIs(first.player.current, order[index])
                    self.assertEqual(first.player.queue, order)
                    self.assertEqual(first.queue_list.count(), len(order) - index - 1)
            self.assertTrue(first.close())

            reopened = open_window()
            self.assertEqual(list(reopened.library.values()), library)
            self.assertEqual(reopened.queue_list.count(), 0)
            self.assertEqual(reopened.player.queue, [])
            self.assertEqual(set(reopened.prefs.allKeys()), {
                "transitions/mode", "transitions/crossfade_seconds",
            })
            self.assertTrue(reopened.mode_buttons["crossfade"].isChecked())
            self.assertEqual(reopened.fade_duration.value(), 3.5)
            reopened.mode_buttons["off"].click()
            reopened.close()

            last = open_window()
            self.assertTrue(last.mode_buttons["off"].isChecked())
            self.assertEqual(last.fade_duration.value(), 3.5)
            last.close()


class LibraryInterface(unittest.TestCase):
    def test_upcoming_order_favorites_and_confirmed_deletion(self):
        with patch.dict(os.environ, {"QT_QPA_PLATFORM": "offscreen"}):
            app = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as tmp, ExitStack() as stack:
            folder = Path(tmp)
            stack.enter_context(patch.multiple(
                database, DATA=folder, CACHE=folder / "cache",
                OUTPUT=folder / "output", DB=folder / "music.db",
            ))
            ids = [database.put_track(f"{name}.wav", name, name, 10)
                   for name in ("A", "B", "C", "D")]
            database.edit_track(ids[0], "A", ["First", "Second"], "", "")
            playlist = database.create_playlist("My list", ids[:2])
            with sqlite3.connect(database.DB) as con:
                con.execute("ALTER TABLE playlists DROP COLUMN cover")
                con.execute("PRAGMA user_version=1")
            database.initialise()
            self.assertEqual(database.playlist_items(playlist), [(0, ids[0]), (1, ids[1])])
            database.set_playlist_cover(playlist, b"saved cover")
            self.assertEqual(database.list_playlists(), [(playlist, "My list", b"saved cover")])
            window = gui.Window(QSettings(str(folder / "prefs.ini"), QSettings.Format.IniFormat))
            window.player.clock.stop()
            window.cover_cache.update({song["path"]: None for song in window.library.values()})
            stack.callback(window.close)
            self.assertIsNotNone(app)
            self.assertEqual(window.playlist_cards.count(), 2)
            self.assertIsNone(window.playlist_id)
            self.assertEqual(window.library[ids[0]]["artist_names"], ["First", "Second"])
            row = window.library_list.itemWidget(window.library_list.item(0))
            artist_buttons = [button.text() for button in row.findChildren(QPushButton)
                              if button.property("artistLink")]
            self.assertEqual(artist_buttons, ["First", "Second"])
            window.navigation.button(5).click()
            window.open_playlist(gui.FAVORITES)
            self.assertFalse(window.playlist_back.isHidden())
            self.assertFalse(window.playlist_library.isHidden())
            window.playlist_back.click()
            self.assertEqual(window.playlist_pages.currentIndex(), 0)
            window.toggle_favorite(window.library[ids[0]])
            window.open_playlist(gui.FAVORITES)
            self.assertEqual(window.playlist_list.count(), 1)
            self.assertTrue(window.playlist_add.isHidden())

            with patch("pcm_playback.Deck.load"), patch("pcm_playback.Deck.play"), \
                    patch.object(window.player, "standby_at_start", return_value=False):
                window.open_playlist(playlist)
                window.navigation.button(5).click()
                row = window.playlist_list.itemWidget(window.playlist_list.item(0))
                next(button for button in row.findChildren(QPushButton)
                     if button.property("songTitle")).click()
                self.assertEqual(window.pages.currentIndex(), 5)
                self.assertEqual(window.player.current["id"], ids[0])
                window.add_song(window.library[ids[2]])
                window.add_song(window.library[ids[3]])
                self.assertEqual([song["id"] for song in window.upcoming_tracks()], [*ids[2:], ids[1]])
                window.open_playback_source()
                self.assertEqual(window.pages.currentIndex(), 0)
                window.open_playback_source()
                self.assertEqual(window.pages.currentIndex(), 5)
                self.assertEqual(window.playlist_id, playlist)
                window.player.skip(1)
                self.assertEqual(window.player.current["id"], ids[2])
                window.shuffle_button.click()
                window.shuffle_button.click()
                self.assertEqual([song["id"] for song in window.upcoming_tracks()], [ids[3], ids[1]])
                for ident in [ids[3], ids[1], ids[0]]:
                    window.player.skip(1)
                    self.assertEqual(window.player.current["id"], ident)
                self.assertEqual([song["id"] for song in window.player.queue], ids[:2])
                self.assertEqual(window.queue_list.count(), 1)
                with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.No):
                    window.delete_library_track(window.library[ids[0]])
                self.assertIn(ids[0], window.library)
                with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
                    window.delete_library_track(window.library[ids[0]])
                self.assertNotIn(ids[0], window.library)
                self.assertEqual(database.playlist_items(playlist), [(1, ids[1])])
                self.assertEqual(window.player.current["id"], ids[1])



class BackgroundTrackPreparation(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.folder = Path(stack.enter_context(TemporaryDirectory()))
        stack.enter_context(patch.multiple(
            database, DATA=self.folder, CACHE=self.folder / "cache",
            OUTPUT=self.folder / "output", DB=self.folder / "music.db",
        ))
        stack.enter_context(patch.dict(os.environ, {"QT_QPA_PLATFORM": "offscreen"}))
        self.app = QApplication.instance() or QApplication([])
        self.path = self.folder / "import-me.wav"
        sf.write(self.path, np.zeros((44100, 2), dtype=np.float32), 44100)
        stack.enter_context(patch.object(
            gui.QFileDialog, "getOpenFileNames", return_value=([str(self.path)], ""),
        ))

    def open_window(self):
        settings = QSettings(str(self.folder / "prefs.ini"), QSettings.Format.IniFormat)
        window = gui.Window(settings)
        self.addCleanup(self.close_window, window)
        return window

    def close_window(self, window):
        window.close()
        self.wait_for(lambda: window.player.job is None and window.import_job is None)

    def wait_for(self, condition):
        deadline = monotonic() + 8
        while not condition() and monotonic() < deadline:
            self.app.processEvents()
            sleep(0.01)
        self.assertTrue(condition())

    def test_import_is_visible_and_playable_before_ready_and_resumes_on_reopen(self):
        started = Event()
        calls = []

        def prepare(track, _report, cancelled):
            calls.append(track)
            if len(calls) == 1:
                started.set()
                while not cancelled():
                    sleep(0.01)
                raise PreparationCancelled()
            analysis = dict(fingerprint=track["fingerprint"], beats=[], downbeats=[], vocal_regions=[])
            database.save_analysis(track["id"], analysis)
            return analysis

        with patch("player.prepare", side_effect=prepare):
            first = self.open_window()
            first.import_files()
            self.wait_for(started.is_set)
            self.assertEqual(first.library_list.count(), 1)
            track, = first.library.values()
            key = track_key(track)
            self.assertEqual(first.preparation_labels[first.library_list][key][0].text(), "Preparing")
            first.add_song(track)
            first.add_song(track)
            self.assertTrue(first.play_button.isEnabled())
            first.player.set_library(first.library.values())
            self.assertEqual(len(first.player.pending_tracks), 1)
            self.assertEqual(len(calls), 1)
            self.close_window(first)
            self.assertIsNone(database.tracks()[0]["analysis"])
            self.assertIsNone(database.tracks()[0]["preparation_error"])

            reopened = self.open_window()
            self.assertEqual(reopened.player.queue, [])
            self.wait_for(lambda: reopened.preparation_labels[reopened.library_list][key][0].text() == "Ready")
            self.assertEqual(len(calls), 2)
            self.assertIsNotNone(database.tracks()[0]["analysis"])
            self.close_window(reopened)

    def test_failed_preparation_persists_and_reimport_retries(self):
        def fail(*_args):
            raise ValueError("Could not read the track")

        with patch("player.prepare", side_effect=fail) as worker, patch("player.log.exception"):
            first = self.open_window()
            first.import_files()
            self.wait_for(lambda: first.preparation_labels[first.library_list] and
                          next(iter(first.preparation_labels[first.library_list].values()))[0].text() == "Failed")
            (label,), = first.preparation_labels[first.library_list].values()
            self.assertEqual(label.toolTip(), "Could not read the track")
            self.assertIn("Could not read the track", database.tracks()[0]["preparation_error"])
            self.close_window(first)
            reopened = self.open_window()
            self.assertEqual(next(iter(reopened.preparation_labels[reopened.library_list].values()))[0].text(), "Failed")
            self.assertFalse(reopened.player.pending_tracks)
            self.assertEqual(worker.call_count, 1)
            reopened.import_files()
            self.wait_for(lambda: worker.call_count == 2 and reopened.player.job is None)
            self.assertEqual(next(iter(reopened.preparation_labels[reopened.library_list].values()))[0].text(), "Failed")
            self.close_window(reopened)
