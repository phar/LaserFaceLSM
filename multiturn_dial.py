import threading
from PyQt5 import QtCore, QtWidgets


class MultiTurnDial(QtWidgets.QDial):
    valueExtendedChanged = QtCore.pyqtSignal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.frame_grabber_lock = threading.Lock()
        self.setRange(0, 256)
        self.setWrapping(False)
        self.setNotchesVisible(True)

        self._turns = 0
        self._last = self.value()
        self._span = self.maximum() - self.minimum() + 1

        self.valueChanged.connect(self._on_value)
        self.currentExt = self._turns * self._span + (self._last - self.minimum())

    def _on_value(self, v: int):
        lo = self.minimum()
        hi = self.maximum()
        if self._last == hi and v == lo:
            self._turns += 1
        elif self._last == lo and v == hi:
            self._turns -= 1
        self._last = v
        self.currentExt = self._turns * self._span + (v - lo)
        self.valueExtendedChanged.emit(self.currentExt)

    def setExtendedValue(self, ext: int, emit: bool = True):
        lo = self.minimum()
        turns, rem = divmod(ext, self._span)
        v = lo + rem
        self._turns = int(turns)
        self._last = int(v)
        if emit:
            self.setValue(int(v))
        else:
            self.blockSignals(True)
            try:
                self.setValue(int(v))
            finally:
                self.blockSignals(False)
            self.currentExt = self._turns * self._span + (int(v) - lo)

    def jogExtended(self, delta: int):
        self.setExtendedValue(self.currentExt + int(delta))
