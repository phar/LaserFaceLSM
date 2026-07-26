# ./scripts/z_stack.py
MENU_LABEL = "Z-Stack Capture"

from PyQt5 import QtCore, QtWidgets
from guiprogress import *
import time
from datetime import datetime
from myutils import *

import os


class ZStackDialog(QtWidgets.QDialog):
	def __init__(self, ctx):
		super().__init__(ctx.main_window)
		self.ctx = ctx
		self.galvo = self.ctx.devices.get("galvo")
		self.mech = self.ctx.devices.get("mech")
		self.parent = ctx.main_window

		self.setWindowTitle("Z-Stack Capture")
		self.resize(560, 380)
		self.plane = None
		root = QtWidgets.QVBoxLayout(self)

		self.lbl = QtWidgets.QLabel("Idle.")
		self.lbl.setWordWrap(True)
		root.addWidget(self.lbl)

		g = QtWidgets.QGroupBox("Z-stack parameters")
		root.addWidget(g)
		form = QtWidgets.QFormLayout(g)
		form.setLabelAlignment(QtCore.Qt.AlignRight)

		# stack directory
		self.stack_dir = QtWidgets.QLineEdit()
		self.stack_dir.setPlaceholderText("Select output directory…")
		self.btn_stack_dir = QtWidgets.QPushButton("Browse…")
		self.btn_stack_dir.clicked.connect(self.on_browse_stack_dir)

		date_str = datetime.now().strftime("%Y%m%d_%H%M%S")
		default_dir = os.path.join(self.parent.config["CAPTURE_OUTPUT_DIR"], date_str)
		self.stack_dir.setText(default_dir)

		dir_row = QtWidgets.QHBoxLayout()
		dir_row.setContentsMargins(0, 0, 0, 0)
		dir_row.addWidget(self.stack_dir, 1)
		dir_row.addWidget(self.btn_stack_dir)
		form.addRow("Stack directory:", dir_row)

		self.start_counts = QtWidgets.QSpinBox()
		self.start_counts.setRange(-2_000_000_000, 2_000_000_000)
		self.start_counts.setSingleStep(100)
		self.start_counts.setAccelerated(True)
		self.start_counts.setKeyboardTracking(False)
		form.addRow("Start (steps):", self.start_counts)

		self.stop_counts = QtWidgets.QSpinBox()
		self.stop_counts.setRange(-2_000_000_000, 2_000_000_000)
		self.stop_counts.setSingleStep(100)
		self.stop_counts.setAccelerated(True)
		self.stop_counts.setKeyboardTracking(False)
		form.addRow("Stop (steps):", self.stop_counts)

		self.frame_count = QtWidgets.QSpinBox()
		self.frame_count.setRange(1, 100000)
		self.frame_count.setValue(25)
		self.frame_count.setAccelerated(True)
		self.frame_count.setKeyboardTracking(False)
		self.frame_count.setToolTip("Number of Z planes between start and stop (inclusive).")
		form.addRow("Frame count:", self.frame_count)

		self.avg_count = QtWidgets.QSpinBox()
		self.avg_count.setRange(1, 100000)
		self.avg_count.setValue(1)
		self.avg_count.setAccelerated(True)
		self.avg_count.setKeyboardTracking(False)
		self.avg_count.setToolTip("Frames to acquire and average per Z plane. 1 disables averaging.")
		form.addRow("Frame averaging:", self.avg_count)

		self.dwell = QtWidgets.QSpinBox()
		self.dwell.setRange(0, 10_000_000)
		self.dwell.setValue(20)
		self.dwell.setAccelerated(True)
		self.dwell.setKeyboardTracking(False)
		form.addRow("Dwell:", self.dwell)

		self.use_roi = QtWidgets.QCheckBox("Capture ROI region")
		form.addRow("ROI:", self.use_roi)

		self.return_to_start = QtWidgets.QCheckBox("Return to start when finished")
		self.return_to_start.setChecked(True)
		form.addRow("Return:", self.return_to_start)

		self.step_preview = QtWidgets.QLabel("")
		self.step_preview.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
		form.addRow("Computed step:", self.step_preview)

		self.total_preview = QtWidgets.QLabel("")
		self.total_preview.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
		form.addRow("Total grabs:", self.total_preview)

		# buttons
		btn_row = QtWidgets.QHBoxLayout()
		root.addLayout(btn_row)

		self.btn_read_start = QtWidgets.QPushButton("Read current → Start")
		self.btn_read_start.clicked.connect(self.on_read_current_to_start)
		btn_row.addWidget(self.btn_read_start)

		self.btn_read_stop = QtWidgets.QPushButton("Read current → Stop")
		self.btn_read_stop.clicked.connect(self.on_read_current_to_stop)
		btn_row.addWidget(self.btn_read_stop)

		btn_row.addStretch(1)

		self.btn_run = QtWidgets.QPushButton("Run Capture")
		self.btn_run.clicked.connect(self.on_run)
		btn_row.addWidget(self.btn_run)

		self.btn_close = QtWidgets.QPushButton("Close")
		self.btn_close.clicked.connect(self.close)
		btn_row.addWidget(self.btn_close)

		# update summary when params change
		for w in (self.start_counts, self.stop_counts, self.frame_count, self.avg_count, self.dwell):
			w.valueChanged.connect(self._update_summary)
		self.stack_dir.textChanged.connect(self._update_summary)
		for w in (self.use_roi, self.return_to_start):
			w.toggled.connect(self._update_summary)

		self._update_summary()

	def on_browse_stack_dir(self):
		start_dir = self.stack_dir.text().strip() or os.getcwd()
		d = QtWidgets.QFileDialog.getExistingDirectory(self, "Select Z-stack directory", start_dir)
		if d:
			self.stack_dir.setText(d)

	def _update_summary(self):
		s = int(self.start_counts.value())
		e = int(self.stop_counts.value())
		n = int(self.frame_count.value())
		avg = int(self.avg_count.value())
		outdir = self.stack_dir.text().strip() or "—"

		step = 0.0 if n <= 1 else (e - s) / float(n - 1)
		self.step_preview.setText(f"{step:.3f} steps / plane")

		total = n * avg
		self.total_preview.setText(f"{total} raw frames ({n} planes × {avg} avg)")

		self.lbl.setText(
			f"Dir={outdir} | Start={s}, Stop={e}, Planes={n}, Avg/plane={avg}, "
			f"Dwell={int(self.dwell.value())}, "
			f"{'ROI' if self.use_roi.isChecked() else 'Full'}, "
			f"{'Return' if self.return_to_start.isChecked() else 'No-return'}"
		)

	def _read_current_z(self):
		if self.mech is None or not self.mech.is_connected():
			raise RuntimeError("Mechanics not connected")
		return self.mech.get_focus_pos_steps()

	def on_read_current_to_start(self):
		try:
			self.start_counts.setValue(self._read_current_z())
		except Exception as ex:
			self.lbl.setText(str(ex))

	def on_read_current_to_stop(self):
		try:
			self.stop_counts.setValue(self._read_current_z())
		except Exception as ex:
			self.lbl.setText(str(ex))

	def on_run(self):
		if self.mech is None or not self.mech.is_connected():
			self.lbl.setText("Mechanics not connected")
			return
		if self.galvo is None or not self.galvo.is_connected():
			self.lbl.setText("Optics not connected")
			return

		s = int(self.start_counts.value())
		e = int(self.stop_counts.value())
		planes = int(self.frame_count.value())
		avg = int(self.avg_count.value())
		dwell = int(self.dwell.value())
		use_roi = bool(self.use_roi.isChecked())
		rts = bool(self.return_to_start.isChecked())

		os.makedirs(self.stack_dir.text(), exist_ok=True)

		popup = ProgressPopupDual(
			parent=self,
			title="Z-Stack Capture",
			step_label="This plane",
			total_label="Overall",
		)
		popup.show()

		cancelled = {"flag": False}
		def _on_cancel():
			cancelled["flag"] = True
			# abort the in-progress frame capture immediately
			if self.galvo.is_connected():
				self.galvo.abort()
			if self.parent.worker is not None:
				self.parent.worker.stop()
		popup.cancelled.connect(_on_cancel)

		def z_at(k: int) -> int:
			if planes <= 1:
				return s
			return int(round(s + (e - s) * (k / float(planes - 1))))

		# build ROI/pitch/dwell from parent state
		roi_dict = self.parent.roi if use_roi and self.parent.roi else None
		roi_target = self.parent.roi_box_px if use_roi else None

		for k in range(planes):
			self.plane = k
			if cancelled["flag"]:
				break

			target_z = z_at(k)

			# move focus using open-loop steps
			self.mech.set_focus_steps(target_z)
			self.mech.wait_settled()

			popup.reset_step()
			if cancelled["flag"]:
				break

			done = QtCore.QEventLoop()

			def _finished(*args, **kwargs):
				done.quit()

			def _error(*args, **kwargs):
				done.quit()

			callback_list = {
				"incrementalReady": None,
				"frameReady": self.on_frame_ready,
				"roiReady": None,
				"error": _error,
				"progressbar_start": None,
				"finished": _finished,
				"progressbar_progress": popup.set_step_percent,
				"roi": roi_dict,
				"roi_target": roi_target,
				"pitch": self.parent.pitch,
				"dwell": dwell,
				"average_count": avg,
			}

			self.parent.capture_single_with_callbacks(callback_list)
			done.exec_()

			popup.set_total_percent((k + 1) / float(planes))

		if cancelled["flag"]:
			popup.close()
			self.lbl.setText("Cancelled")
			return

		popup.set_complete()

		if rts:
			self.mech.set_focus_steps(s)
			self.mech.wait_settled()

		self.lbl.setText(f"Done — {planes} planes saved to {self.stack_dir.text()}")

	def on_frame_ready(self, frame, w, h):
		self.parent.on_full_frame(frame, w, h)

		meta = dict(self.galvo.params)
		meta.update(self.mech.params)
		if self.mech.is_connected():
			meta.update(self.mech.get_status().to_dict())

		path = os.path.join(self.stack_dir.text(), str(time.time()) + ".png")
		try:
			save_scan(frame, path, meta)
		except Exception as e:
			print(f"Save error: {e}")


def run(ctx):
	return ZStackDialog(ctx)
