# ./scripts/hello_gui.py
MENU_LABEL = "Hello Test"

from PyQt5 import QtCore, QtWidgets


class HelloDialog(QtWidgets.QDialog):
	def __init__(self, ctx):
		super().__init__(ctx.main_window)
		self.ctx = ctx
		self.galvo = self.ctx.devices.get("galvo")
		self.mech = self.ctx.devices.get("mech")
		self.parent = ctx.main_window
		self.setWindowTitle("Hello Script (non-blocking)")
		self.resize(420, 160)

		layout = QtWidgets.QVBoxLayout(self)

		info = QtWidgets.QLabel(
			"This dialog is shown with show() (non-modal).\n"
			"It can access your app objects via ctx."
		)
		layout.addWidget(info)

		self.lbl = QtWidgets.QLabel("")
		layout.addWidget(self.lbl)

		btn_row = QtWidgets.QHBoxLayout()
		layout.addLayout(btn_row)

		b1 = QtWidgets.QPushButton("Read config keys")
		b1.clicked.connect(self.on_read_config)
		btn_row.addWidget(b1)

		b2 = QtWidgets.QPushButton("Ping devices")
		b2.clicked.connect(self.on_ping)
		btn_row.addWidget(b2)

		b4 = QtWidgets.QPushButton("Test Frame Grab")
		b4.clicked.connect(self.on_test_frame)
		btn_row.addWidget(b4)


		b3 = QtWidgets.QPushButton("Close")
		b3.clicked.connect(self.close)
		btn_row.addWidget(b3)

		self._tick = 0
		self.timer = QtCore.QTimer(self)
		self.timer.timeout.connect(self.on_tick)
		self.timer.start(500)

	def on_tick(self):
		self._tick += 1
		self.setWindowTitle(f"Hello Script (t={self._tick})")

	def on_read_config(self):
		keys = sorted(list((self.ctx.config or {}).keys()))
		self.lbl.setText(f"config keys: {keys[:12]}{' ...' if len(keys)>12 else ''}")

	def on_ping(self):
		g = (self.galvo.is_connected() if self.galvo and hasattr(self.galvo, "is_connected") else None)
		m = (self.mech.is_connected() if self.mech and hasattr(self.mech, "is_connected") else None)
		self.lbl.setText(f"galvo connected: {g} | mech connected: {m}")

	def on_test_frame(self):
		callback_list = {"incrementalReady":None,
							"frameReady":self.on_frame_ready,
							"roiReady":None,
							"error":None,
							"progressbar_start":self.parent._show_progress,
							"finished":self.parent.on_worker_finished_single,
							"progressbar_progress":self.parent._on_progress,
							"roi":None,
							"roi_target":None,
							"pitch":None,
							"average_count":None
							}
		self.parent.capture_single_with_callbacks(callback_list)

	def on_frame_ready(self,frame,h,w):
		self.lbl.setText(f"hey i got a frame!")

def run(ctx):
	# return a QWidget/QDialog; main app will call show() (non-blocking)
	return HelloDialog(ctx)

