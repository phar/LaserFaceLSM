from PyQt5 import QtCore, QtWidgets
import time

def _to_percent(x: float) -> int:
    # accept 0..1 or 0..100
    if x <= 1.0:
        x *= 100.0
    return int(max(0.0, min(100.0, x)))
    

class ProgressPopup(QtWidgets.QDialog):
	cancelled = QtCore.pyqtSignal()

	def __init__(self, parent=None, title="Working…"):
		super().__init__(parent)
		self.setWindowTitle(title)
		self.setModal(False)
		self.setAttribute(QtCore.Qt.WA_DeleteOnClose, True)

		self.bar = QtWidgets.QProgressBar()
		self.bar.setRange(0, 100)
		self.bar.setValue(0)

		self.lbl = QtWidgets.QLabel("0%")
		self.eta_lbl = QtWidgets.QLabel("ETA: —")

		self.btn_cancel = QtWidgets.QPushButton("Cancel")
		self.btn_cancel.clicked.connect(self._on_cancel)

		row = QtWidgets.QHBoxLayout()
		row.addWidget(self.lbl)
		row.addWidget(self.eta_lbl)
		row.addStretch(1)
		row.addWidget(self.btn_cancel)

		layout = QtWidgets.QVBoxLayout(self)
		layout.addWidget(self.bar)
		layout.addLayout(row)

		self._t0 = None
		self._last_p = 0

	def _on_cancel(self):
		self.btn_cancel.setEnabled(False)
		self.cancelled.emit()

	@QtCore.pyqtSlot(int)
	def set_percent(self, p: int):
		p = max(0, min(100, int(p)))

		now = time.monotonic()

		if self._t0 is None and p > 0:
			self._t0 = now
			self.bar.setValue(p)
			self.lbl.setText(f"{p}%")
			self.eta_lbl.setText("ETA: —")
			self._last_p = p
			return

		self.bar.setValue(p)
		self.lbl.setText(f"{p}%")

		elapsed = now - self._t0 if self._t0 is not None else 0.0
		if elapsed <= 1e-6 or p <= 0:
			self.eta_lbl.setText("ETA: —")
		else:
			rate = p / elapsed                   # % per second
			if rate > 0:
				remaining = (100 - p) / rate
				self.eta_lbl.setText(f"ETA: {self._fmt_time(remaining)}")
			else:
				self.eta_lbl.setText("ETA: —")

		self._last_p = p

	@QtCore.pyqtSlot()
	def set_complete(self):
		self.set_percent(100)
		self.eta_lbl.setText("ETA: done")
		self.btn_cancel.setEnabled(False)
		self.close()

	@staticmethod
	def _fmt_time(sec: float) -> str:
		sec = int(sec)
		m, s = divmod(sec, 60)
		h, m = divmod(m, 60)
		if h:
			return f"{h:d}:{m:02d}:{s:02d}"
		return f"{m:d}:{s:02d}"
		

class ProgressPopupDual(QtWidgets.QDialog):
	cancelled = QtCore.pyqtSignal()

	def __init__(self, parent=None, title="Working…",
				 step_label="Step", total_label="Total"):
		super().__init__(parent)
		self.setWindowTitle(title)
		self.setModal(False)
		self.setAttribute(QtCore.Qt.WA_DeleteOnClose, True)

		# ----- bars -----
		self.step_bar = QtWidgets.QProgressBar()
		self.step_bar.setRange(0, 100)
		self.step_bar.setValue(0)

		self.total_bar = QtWidgets.QProgressBar()
		self.total_bar.setRange(0, 100)
		self.total_bar.setValue(0)

		# ----- labels / eta -----
		self.step_title = QtWidgets.QLabel(step_label)
		self.total_title = QtWidgets.QLabel(total_label)

		self.step_pct = QtWidgets.QLabel("0%")
		self.total_pct = QtWidgets.QLabel("0%")

		self.step_eta = QtWidgets.QLabel("ETA(step): —")
		self.total_eta = QtWidgets.QLabel("ETA(total): —")

		self.btn_cancel = QtWidgets.QPushButton("Cancel")
		self.btn_cancel.clicked.connect(self._on_cancel)

		# ----- layout -----
		layout = QtWidgets.QVBoxLayout(self)

		layout.addWidget(self.step_title)
		layout.addWidget(self.step_bar)
		step_row = QtWidgets.QHBoxLayout()
		step_row.addWidget(self.step_pct)
		step_row.addWidget(self.step_eta)
		step_row.addStretch(1)
		layout.addLayout(step_row)

		layout.addSpacing(6)

		layout.addWidget(self.total_title)
		layout.addWidget(self.total_bar)
		total_row = QtWidgets.QHBoxLayout()
		total_row.addWidget(self.total_pct)
		total_row.addWidget(self.total_eta)
		total_row.addStretch(1)
		total_row.addWidget(self.btn_cancel)
		layout.addLayout(total_row)

		# timers for ETA
		self._t0_step = None
		self._t0_total = None

	def _on_cancel(self):
		self.btn_cancel.setEnabled(False)
		self.cancelled.emit()

	# ---------- STEP ----------
	@QtCore.pyqtSlot(float)
	def set_step_percent(self, p: float):
		p = _to_percent(p)
		self._set_percent(
			p=int(p),
			bar=self.step_bar,
			pct_lbl=self.step_pct,
			eta_lbl=self.step_eta,
			t0_attr="_t0_step",
			eta_prefix="ETA(step): "
		)

	@QtCore.pyqtSlot()
	def reset_step(self):
		self._t0_step = None
		self.step_bar.setValue(0)
		self.step_pct.setText("0%")
		self.step_eta.setText("ETA(step): —")

	# ---------- TOTAL ----------
	@QtCore.pyqtSlot(float)
	def set_total_percent(self, p: float):
		p = _to_percent(p)
		self._set_percent(
			p=int(p),
			bar=self.total_bar,
			pct_lbl=self.total_pct,
			eta_lbl=self.total_eta,
			t0_attr="_t0_total",
			eta_prefix="ETA(total): "
		)

	@QtCore.pyqtSlot()
	def set_complete(self):
		self.set_step_percent(100.0)
		self.set_total_percent(100.0)
		self.step_eta.setText("ETA(step): done")
		self.total_eta.setText("ETA(total): done")
		self.btn_cancel.setEnabled(False)
		self.close()

	# ---------- core ----------
	def _set_percent(self, *, p, bar, pct_lbl, eta_lbl, t0_attr, eta_prefix):
		p = max(0, min(100, int(p)))
		now = time.monotonic()

		t0 = getattr(self, t0_attr)
		if t0 is None and p > 0:
			setattr(self, t0_attr, now)
			t0 = now

		bar.setValue(p)
		pct_lbl.setText(f"{p}%")

		if t0 is None or p <= 0:
			eta_lbl.setText(f"{eta_prefix}—")
			return

		elapsed = now - t0
		if elapsed <= 1e-6:
			eta_lbl.setText(f"{eta_prefix}—")
			return

		rate = p / elapsed  # % per second
		if rate <= 0:
			eta_lbl.setText(f"{eta_prefix}—")
			return

		remaining = (100 - p) / rate
		eta_lbl.setText(f"{eta_prefix}{self._fmt_time(remaining)}")

	@staticmethod
	def _fmt_time(sec: float) -> str:
		sec = int(sec)
		m, s = divmod(sec, 60)
		h, m = divmod(m, 60)
		if h:
			return f"{h:d}:{m:02d}:{s:02d}"
		return f"{m:d}:{s:02d}"
