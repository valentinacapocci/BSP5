"""Qt playback for prepared WAVs; ML inference never blocks the audio thread."""
from PySide6.QtCore import QObject, QUrl
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer


class Player(QObject):
    def __init__(self,parent=None):
        super().__init__(parent)
        self.media = QMediaPlayer(self)
        self.audio = QAudioOutput(self)
        self.audio.setVolume(.75)
        self.media.setAudioOutput(self.audio)

    def open(self,path):
        self.media.stop()
        self.media.setSource(QUrl())
        self.media.setSource(QUrl.fromLocalFile(str(path)))
        self.media.play()

    def toggle(self):
        if self.media.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.media.pause()
        else:
            self.media.play()
