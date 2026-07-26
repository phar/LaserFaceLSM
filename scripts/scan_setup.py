# ./scripts/scan_setup.py
#
# Plugin: combined beam position + scan area configuration.
# Position the beam, set it as scan center, configure scan size.
#
MENU_LABEL = "Scan Setup"

from PyQt5 import QtCore, QtWidgets


class ScanSetupDialog(QtWidgets.QDialog):
    def __init__(self, ctx):
        super().__init__(ctx.main_window)
        self.ctx = ctx
        self.galvo = ctx.devices.get("galvo")

        self.setWindowTitle("Scan Setup")
        self.setMinimumWidth(420)

        root = QtWidgets.QVBoxLayout(self)

        # ---- Beam Position ----
        pos_grp = QtWidgets.QGroupBox("Beam Position")
        pos_form = QtWidgets.QFormLayout(pos_grp)

        self.x_spin = QtWidgets.QSpinBox()
        self.x_spin.setRange(0, 65535)
        self.x_spin.setSingleStep(100)
        self.x_spin.setAccelerated(True)
        self.x_spin.setKeyboardTracking(False)
        pos_form.addRow("X (DAC):", self.x_spin)

        self.y_spin = QtWidgets.QSpinBox()
        self.y_spin.setRange(0, 65535)
        self.y_spin.setSingleStep(100)
        self.y_spin.setAccelerated(True)
        self.y_spin.setKeyboardTracking(False)
        pos_form.addRow("Y (DAC):", self.y_spin)

        self.live_check = QtWidgets.QCheckBox("Live update (move on value change)")
        pos_form.addRow(self.live_check)

        self.power_label = QtWidgets.QLabel("Power: —")
        pos_form.addRow("Transmit:", self.power_label)

        pos_btn_row = QtWidgets.QHBoxLayout()
        self.btn_move = QtWidgets.QPushButton("Move Beam")
        self.btn_move.clicked.connect(self.on_move)
        pos_btn_row.addWidget(self.btn_move)

        self.btn_goto_center = QtWidgets.QPushButton("Go to Scan Center")
        self.btn_goto_center.clicked.connect(self.on_goto_center)
        pos_btn_row.addWidget(self.btn_goto_center)

        self.btn_read_power = QtWidgets.QPushButton("Read Power")
        self.btn_read_power.clicked.connect(self.on_read_power)
        pos_btn_row.addWidget(self.btn_read_power)

        pos_form.addRow(pos_btn_row)
        root.addWidget(pos_grp)

        # ---- Scan Area ----
        area_grp = QtWidgets.QGroupBox("Scan Area")
        area_form = QtWidgets.QFormLayout(area_grp)

        self.cx_spin = QtWidgets.QSpinBox()
        self.cx_spin.setRange(0, 65535)
        self.cx_spin.setSingleStep(100)
        self.cx_spin.setAccelerated(True)
        area_form.addRow("Center X:", self.cx_spin)

        self.cy_spin = QtWidgets.QSpinBox()
        self.cy_spin.setRange(0, 65535)
        self.cy_spin.setSingleStep(100)
        self.cy_spin.setAccelerated(True)
        area_form.addRow("Center Y:", self.cy_spin)

        self.xsize_spin = QtWidgets.QSpinBox()
        self.xsize_spin.setRange(1, 65535)
        self.xsize_spin.setSingleStep(500)
        self.xsize_spin.setAccelerated(True)
        area_form.addRow("Scan Width:", self.xsize_spin)

        self.ysize_spin = QtWidgets.QSpinBox()
        self.ysize_spin.setRange(1, 65535)
        self.ysize_spin.setSingleStep(500)
        self.ysize_spin.setAccelerated(True)
        area_form.addRow("Scan Height:", self.ysize_spin)

        self.range_label = QtWidgets.QLabel("")
        area_form.addRow(self.range_label)

        area_btn_row = QtWidgets.QHBoxLayout()
        self.btn_use_beam_pos = QtWidgets.QPushButton("Use Beam Position as Center")
        self.btn_use_beam_pos.clicked.connect(self.on_use_beam_pos)
        area_btn_row.addWidget(self.btn_use_beam_pos)

        self.btn_apply = QtWidgets.QPushButton("Apply Scan Area")
        self.btn_apply.clicked.connect(self.on_apply)
        area_btn_row.addWidget(self.btn_apply)

        self.btn_save = QtWidgets.QPushButton("Save")
        self.btn_save.clicked.connect(self.on_save)
        area_btn_row.addWidget(self.btn_save)

        area_form.addRow(area_btn_row)
        root.addWidget(area_grp)

        # ---- Status / Close ----
        self.lbl = QtWidgets.QLabel("")
        self.lbl.setWordWrap(True)
        root.addWidget(self.lbl)

        close_row = QtWidgets.QHBoxLayout()
        close_row.addStretch()
        self.btn_close = QtWidgets.QPushButton("Close")
        self.btn_close.clicked.connect(self.close)
        close_row.addWidget(self.btn_close)
        root.addLayout(close_row)

        # Live update connections
        self.x_spin.valueChanged.connect(self._on_live)
        self.y_spin.valueChanged.connect(self._on_live)
        self.cx_spin.valueChanged.connect(self._update_range)
        self.cy_spin.valueChanged.connect(self._update_range)
        self.xsize_spin.valueChanged.connect(self._update_range)
        self.ysize_spin.valueChanged.connect(self._update_range)

        self._load_from_params()

    def _load_from_params(self):
        if not self.galvo:
            return
        p = self.galvo.params
        xc = int(p.get("XCENTER", 18500))
        yc = int(p.get("YCENTER", 16000))
        self.x_spin.setValue(xc)
        self.y_spin.setValue(yc)
        self.cx_spin.setValue(xc)
        self.cy_spin.setValue(yc)
        self.xsize_spin.setValue(int(p.get("XSIZE", 5000)))
        self.ysize_spin.setValue(int(p.get("YSIZE", 5000)))
        self._update_range()

    def _update_range(self):
        cx, cy = self.cx_spin.value(), self.cy_spin.value()
        w, h = self.xsize_spin.value(), self.ysize_spin.value()
        self.range_label.setText(
            f"X: {cx - w//2} – {cx + w//2}  |  Y: {cy - h//2} – {cy + h//2}"
        )

    def _on_live(self):
        if self.live_check.isChecked():
            self.on_move()

    def on_move(self):
        if not self.galvo or not self.galvo.is_connected():
            self.lbl.setText("Galvo not connected")
            return
        x, y = self.x_spin.value(), self.y_spin.value()
        self.galvo.set_xy(x, y)
        self.lbl.setText(f"Beam at ({x}, {y})")

    def on_goto_center(self):
        xc = self.cx_spin.value()
        yc = self.cy_spin.value()
        self.x_spin.setValue(xc)
        self.y_spin.setValue(yc)
        if not self.live_check.isChecked():
            self.on_move()

    def on_use_beam_pos(self):
        """Copy current beam position to scan center, apply and save immediately."""
        x, y = self.x_spin.value(), self.y_spin.value()
        self.cx_spin.setValue(x)
        self.cy_spin.setValue(y)
        self.on_save()
        self.lbl.setText(f"✓ Scan center set to ({x}, {y}) and saved.")

    def on_read_power(self):
        if not self.galvo or not self.galvo.is_connected():
            self.power_label.setText("Power: N/C")
            return
        try:
            val = self.galvo.read_power()
            self.power_label.setText(f"Power: {val}")
        except Exception:
            self.power_label.setText("Power: err")

    def on_apply(self):
        if not self.galvo:
            self.lbl.setText("Galvo not connected")
            return
        self.galvo.params["XCENTER"] = self.cx_spin.value()
        self.galvo.params["YCENTER"] = self.cy_spin.value()
        self.galvo.params["XSIZE"] = self.xsize_spin.value()
        self.galvo.params["YSIZE"] = self.ysize_spin.value()
        self._update_range()
        self.lbl.setText("✓ Applied — next scan uses these settings")
        # Restart continuous scan if running so new area takes effect immediately
        mw = self.ctx.main_window
        if hasattr(mw, '_restart_continuous_if_running'):
            mw._restart_continuous_if_running()

    def on_save(self):
        self.on_apply()
        if not self.galvo:
            return
        try:
            self.galvo.save_config()
            self.lbl.setText(self.lbl.text() + f"\n✓ Saved to {self.galvo.config_file}")
        except Exception as e:
            self.lbl.setText(f"Save failed: {e}")


def run(ctx):
    return ScanSetupDialog(ctx)
