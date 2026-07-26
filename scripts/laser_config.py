"""
Laser + Thermal Configuration

Configure laser driver channels (labels, default mA, ramp times)
and thermal controller settings (setpoints, PI gains, tolerances).
Live temperature readout when connected.

Callable from the GUI via Tools menu.
"""

MENU_LABEL = "Laser & Thermal Settings"

import json
import time
from PyQt5 import QtWidgets, QtCore, QtGui

CONFIG_FILE = "laser_thermal.conf"

DEFAULTS = {
    "CH1_MA": 20.0, "CH2_MA": 0.0, "CH3_MA": 0.0, "CH4_MA": 0.0,
    "CH1_EN": 0, "CH2_EN": 0, "CH3_EN": 0, "CH4_EN": 0,
    "CH1_RAMP": 500, "CH2_RAMP": 500, "CH3_RAMP": 500, "CH4_RAMP": 500,
    "CH1_LABEL": "650nM", "CH2_LABEL": "1064nM", "CH3_LABEL": "N/C", "CH4_LABEL": "N/C",
    "TH1_TSET": 15.0, "TH2_TSET": -20.0,
    "TH1_TOL": 0.7, "TH2_TOL": 1.0,
    "TH1_KPC": 0.12, "TH1_KIC": 0.0010,
    "TH1_KPH": 0.0, "TH1_KIH": 0.0,
    "TH1_EN": 1, "TH2_EN": 1,
}


def load_config():
    try:
        with open(CONFIG_FILE) as f:
            cfg = json.load(f)
        for k, v in DEFAULTS.items():
            cfg.setdefault(k, v)
        return cfg
    except FileNotFoundError:
        return dict(DEFAULTS)


def save_config(cfg):
    with open(CONFIG_FILE, "w") as f:
        json.dump(cfg, f, indent=2)


class TempMonitor(QtCore.QThread):
    """Polls thermal and laser feedback status in a background thread."""
    updated = QtCore.pyqtSignal(dict)

    def __init__(self, driver, interval_ms=2000):
        super().__init__()
        self.driver = driver
        self.interval_ms = interval_ms
        self._running = False
        self._fb_divider = 0

    def run(self):
        self._running = True
        while self._running:
            if self.driver and self.driver.is_connected():
                data = {}
                for ch in (1, 2):
                    try:
                        r = self.driver.send_cmd(f"THERM:CH{ch}:T?", True)
                        data[f"T{ch}"] = float(r.strip()) if r.strip() != "NAN" else None
                    except:
                        data[f"T{ch}"] = None
                    try:
                        r = self.driver.send_cmd(f"THERM:CH{ch}:EN?", True)
                        data[f"EN{ch}"] = r.strip() == "1"
                    except:
                        data[f"EN{ch}"] = False
                # Poll FB every other cycle
                self._fb_divider = (self._fb_divider + 1) % 2
                if self._fb_divider == 0:
                    for ch in range(1, 5):
                        try:
                            r = self.driver.send_cmd(f"LASER:CH{ch}:FB?", True)
                            data[f"FB{ch}"] = float(r.strip())
                        except:
                            data[f"FB{ch}"] = None
                self.updated.emit(data)
            self.msleep(self.interval_ms)

    def stop(self):
        self._running = False
        self.wait(2000)


class LaserThermalConfigDialog(QtWidgets.QDialog):
    def __init__(self, parent=None, driver=None):
        super().__init__(parent)
        self.setWindowTitle("Laser + Thermal Configuration")
        self.setMinimumWidth(500)
        self.cfg = load_config()
        self.driver = driver

        layout = QtWidgets.QVBoxLayout(self)
        tabs = QtWidgets.QTabWidget()
        layout.addWidget(tabs)

        # ---- Laser tab ----
        laser_tab = QtWidgets.QWidget()
        laser_layout = QtWidgets.QVBoxLayout(laser_tab)
        self.laser_rows = {}
        for ch in range(1, 5):
            grp = QtWidgets.QGroupBox(f"Channel {ch}")
            gl = QtWidgets.QFormLayout(grp)

            label = QtWidgets.QLineEdit(self.cfg.get(f"CH{ch}_LABEL", ""))
            ma = QtWidgets.QDoubleSpinBox()
            ma.setRange(0, 200)
            ma.setDecimals(1)
            ma.setSuffix(" mA")
            ma.setValue(self.cfg.get(f"CH{ch}_MA", 0.0))

            ramp = QtWidgets.QSpinBox()
            ramp.setRange(0, 60000)
            ramp.setSuffix(" ms")
            ramp.setValue(self.cfg.get(f"CH{ch}_RAMP", 500))

            gl.addRow("Label:", label)
            gl.addRow("Default mA:", ma)
            gl.addRow("Ramp time:", ramp)

            # Live measured current from feedback ADC
            fb_lbl = QtWidgets.QLabel("--.- mA")
            fb_lbl.setFont(QtGui.QFont("Courier", 12, QtGui.QFont.Bold))
            fb_lbl.setStyleSheet("color: gray")
            gl.addRow("Measured:", fb_lbl)

            self.laser_rows[ch] = {"label": label, "ma": ma, "ramp": ramp, "fb": fb_lbl}
            laser_layout.addWidget(grp)
        tabs.addTab(laser_tab, "Laser")

        # ---- Thermal tab ----
        therm_tab = QtWidgets.QWidget()
        therm_layout = QtWidgets.QVBoxLayout(therm_tab)

        # Live temperature display
        temp_grp = QtWidgets.QGroupBox("Live Temperature")
        temp_gl = QtWidgets.QGridLayout(temp_grp)
        self.temp_labels = {}
        self.status_labels = {}
        for i, ch in enumerate((1, 2)):
            name = "Laser Block" if ch == 1 else "Cold Plate"
            temp_gl.addWidget(QtWidgets.QLabel(f"CH{ch} ({name}):"), i, 0)
            tl = QtWidgets.QLabel("--.- °C")
            tl.setFont(QtGui.QFont("Courier", 16, QtGui.QFont.Bold))
            self.temp_labels[ch] = tl
            temp_gl.addWidget(tl, i, 1)
            sl = QtWidgets.QLabel("")
            self.status_labels[ch] = sl
            temp_gl.addWidget(sl, i, 2)
        therm_layout.addWidget(temp_grp)

        # CH1 config (PI regulated)
        ch1_grp = QtWidgets.QGroupBox("CH1 — Laser Block (PI Regulated)")
        ch1_gl = QtWidgets.QFormLayout(ch1_grp)

        self.th1_tset = QtWidgets.QDoubleSpinBox()
        self.th1_tset.setRange(-40, 60)
        self.th1_tset.setDecimals(1)
        self.th1_tset.setSuffix(" °C")
        self.th1_tset.setValue(self.cfg.get("TH1_TSET", 15.0))

        self.th1_tol = QtWidgets.QDoubleSpinBox()
        self.th1_tol.setRange(0.1, 10)
        self.th1_tol.setDecimals(2)
        self.th1_tol.setSuffix(" °C")
        self.th1_tol.setValue(self.cfg.get("TH1_TOL", 0.7))

        self.th1_kpc = QtWidgets.QDoubleSpinBox()
        self.th1_kpc.setRange(0, 10)
        self.th1_kpc.setDecimals(4)
        self.th1_kpc.setValue(self.cfg.get("TH1_KPC", 0.12))

        self.th1_kic = QtWidgets.QDoubleSpinBox()
        self.th1_kic.setRange(0, 1)
        self.th1_kic.setDecimals(6)
        self.th1_kic.setValue(self.cfg.get("TH1_KIC", 0.001))

        self.th1_kph = QtWidgets.QDoubleSpinBox()
        self.th1_kph.setRange(0, 10)
        self.th1_kph.setDecimals(4)
        self.th1_kph.setValue(self.cfg.get("TH1_KPH", 0.0))

        self.th1_kih = QtWidgets.QDoubleSpinBox()
        self.th1_kih.setRange(0, 1)
        self.th1_kih.setDecimals(6)
        self.th1_kih.setValue(self.cfg.get("TH1_KIH", 0.0))

        self.th1_en = QtWidgets.QCheckBox("Enabled")
        self.th1_en.setChecked(bool(self.cfg.get("TH1_EN", 1)))

        ch1_gl.addRow("Setpoint:", self.th1_tset)
        ch1_gl.addRow("Tolerance:", self.th1_tol)
        ch1_gl.addRow("Kp Cool:", self.th1_kpc)
        ch1_gl.addRow("Ki Cool:", self.th1_kic)
        ch1_gl.addRow("Kp Heat:", self.th1_kph)
        ch1_gl.addRow("Ki Heat:", self.th1_kih)
        ch1_gl.addRow("", self.th1_en)
        therm_layout.addWidget(ch1_grp)

        # CH2 config (always-on cooling)
        ch2_grp = QtWidgets.QGroupBox("CH2 — Cold Plate (Always-On Cooling)")
        ch2_gl = QtWidgets.QFormLayout(ch2_grp)

        self.th2_tset = QtWidgets.QDoubleSpinBox()
        self.th2_tset.setRange(-60, 60)
        self.th2_tset.setDecimals(1)
        self.th2_tset.setSuffix(" °C")
        self.th2_tset.setValue(self.cfg.get("TH2_TSET", -20.0))

        self.th2_en = QtWidgets.QCheckBox("Enabled")
        self.th2_en.setChecked(bool(self.cfg.get("TH2_EN", 1)))

        ch2_gl.addRow("Setpoint (LED indicator):", self.th2_tset)
        ch2_gl.addRow("", self.th2_en)
        therm_layout.addWidget(ch2_grp)

        # Apply to device button
        apply_btn = QtWidgets.QPushButton("Apply to Device Now")
        apply_btn.clicked.connect(self.on_apply_device)
        therm_layout.addWidget(apply_btn)

        therm_layout.addStretch()
        tabs.addTab(therm_tab, "Thermal")

        # ---- Buttons ----
        btn_row = QtWidgets.QHBoxLayout()
        save_btn = QtWidgets.QPushButton("Save Config")
        save_btn.clicked.connect(self.on_save)
        cancel_btn = QtWidgets.QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        reset_btn = QtWidgets.QPushButton("Reset Defaults")
        reset_btn.clicked.connect(self.on_reset)
        save_device_btn = QtWidgets.QPushButton("Save to Device EEPROM")
        save_device_btn.clicked.connect(self.on_save_device)
        btn_row.addWidget(reset_btn)
        btn_row.addStretch()
        btn_row.addWidget(cancel_btn)
        btn_row.addWidget(save_btn)
        btn_row.addWidget(save_device_btn)
        layout.addLayout(btn_row)

        # Start temp monitor in background thread — won't block event loop
        self.monitor = TempMonitor(self.driver)
        self.monitor.updated.connect(self._update_temps)
        self.monitor.start()

    def _update_temps(self, data):
        for ch in (1, 2):
            t = data.get(f"T{ch}")
            en = data.get(f"EN{ch}", False)
            lbl = self.temp_labels[ch]
            if t is not None:
                lbl.setText(f"{t:.2f} °C")
                sp = self.th1_tset.value() if ch == 1 else self.th2_tset.value()
                if ch == 1:
                    tol = self.th1_tol.value()
                    if abs(t - sp) <= tol:
                        lbl.setStyleSheet("color: green")
                    else:
                        lbl.setStyleSheet("color: red")
                else:
                    lbl.setStyleSheet("color: cyan" if t <= sp else "color: orange")
            else:
                lbl.setText("--.- °C")
                lbl.setStyleSheet("color: gray")
            self.status_labels[ch].setText("ON" if en else "OFF")
        # Update laser feedback current readouts
        for ch in range(1, 5):
            fb = data.get(f"FB{ch}")
            lbl = self.laser_rows[ch]["fb"]
            if fb is not None:
                lbl.setText(f"{fb:.1f} mA")
                lbl.setStyleSheet("color: #00ff88" if fb > 0.5 else "color: gray")

    def _gather_therm_cfg(self):
        self.cfg["TH1_TSET"] = self.th1_tset.value()
        self.cfg["TH1_TOL"] = self.th1_tol.value()
        self.cfg["TH1_KPC"] = self.th1_kpc.value()
        self.cfg["TH1_KIC"] = self.th1_kic.value()
        self.cfg["TH1_KPH"] = self.th1_kph.value()
        self.cfg["TH1_KIH"] = self.th1_kih.value()
        self.cfg["TH1_EN"] = 1 if self.th1_en.isChecked() else 0
        self.cfg["TH2_TSET"] = self.th2_tset.value()
        self.cfg["TH2_EN"] = 1 if self.th2_en.isChecked() else 0

    def on_save(self):
        for ch in range(1, 5):
            r = self.laser_rows[ch]
            self.cfg[f"CH{ch}_LABEL"] = r["label"].text()
            self.cfg[f"CH{ch}_MA"] = r["ma"].value()
            self.cfg[f"CH{ch}_RAMP"] = r["ramp"].value()
        self._gather_therm_cfg()
        save_config(self.cfg)
        # Push laser MA/ramp to driver params and device immediately
        if self.driver and self.driver.is_connected():
            for ch in range(1, 5):
                ma = self.cfg[f"CH{ch}_MA"]
                ramp = self.cfg[f"CH{ch}_RAMP"]
                self.driver.params[f"CH{ch}_MA"] = ma
                self.driver.params[f"CH{ch}_RAMP"] = ramp
                self.driver.send_cmd(f"LASER:CH{ch}:MA {ma:.3f}")
                self.driver.send_cmd(f"LASER:CH{ch}:RAMP {ramp}")
        elif self.driver:
            # Not connected — at least update params so next connect sends correct values
            for ch in range(1, 5):
                self.driver.params[f"CH{ch}_MA"] = self.cfg[f"CH{ch}_MA"]
                self.driver.params[f"CH{ch}_RAMP"] = self.cfg[f"CH{ch}_RAMP"]
        QtWidgets.QMessageBox.information(self, "Saved", "Configuration saved to file.")
        self.accept()

    def on_apply_device(self):
        if not self.driver or not self.driver.is_connected():
            QtWidgets.QMessageBox.warning(self, "Not Connected", "Device not connected.")
            return
        self._gather_therm_cfg()
        try:
            self.driver.send_cmd(f"THERM:CH1:TSET {self.cfg['TH1_TSET']:.3f}")
            self.driver.send_cmd(f"THERM:CH1:TOL {self.cfg['TH1_TOL']:.3f}")
            self.driver.send_cmd(f"THERM:CH1:KPC {self.cfg['TH1_KPC']:.6f}")
            self.driver.send_cmd(f"THERM:CH1:KIC {self.cfg['TH1_KIC']:.6f}")
            self.driver.send_cmd(f"THERM:CH1:KPH {self.cfg['TH1_KPH']:.6f}")
            self.driver.send_cmd(f"THERM:CH1:KIH {self.cfg['TH1_KIH']:.6f}")
            self.driver.send_cmd(f"THERM:CH1:{'ON' if self.cfg['TH1_EN'] else 'OFF'}")
            self.driver.send_cmd(f"THERM:CH2:TSET {self.cfg['TH2_TSET']:.3f}")
            self.driver.send_cmd(f"THERM:CH2:{'ON' if self.cfg['TH2_EN'] else 'OFF'}")
            QtWidgets.QMessageBox.information(self, "Applied", "Thermal settings applied to device.")
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, "Error", f"Failed to apply: {e}")

    def on_save_device(self):
        if not self.driver or not self.driver.is_connected():
            QtWidgets.QMessageBox.warning(self, "Not Connected", "Device not connected.")
            return
        self.on_apply_device()
        try:
            self.driver.send_cmd("SAVE")
            QtWidgets.QMessageBox.information(self, "Saved", "Configuration saved to device EEPROM.")
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, "Error", f"Failed to save: {e}")

    def on_reset(self):
        for ch in range(1, 5):
            r = self.laser_rows[ch]
            r["label"].setText(DEFAULTS[f"CH{ch}_LABEL"])
            r["ma"].setValue(DEFAULTS[f"CH{ch}_MA"])
            r["ramp"].setValue(DEFAULTS[f"CH{ch}_RAMP"])
        self.th1_tset.setValue(DEFAULTS["TH1_TSET"])
        self.th1_tol.setValue(DEFAULTS["TH1_TOL"])
        self.th1_kpc.setValue(DEFAULTS["TH1_KPC"])
        self.th1_kic.setValue(DEFAULTS["TH1_KIC"])
        self.th1_kph.setValue(DEFAULTS["TH1_KPH"])
        self.th1_kih.setValue(DEFAULTS["TH1_KIH"])
        self.th1_en.setChecked(True)
        self.th2_tset.setValue(DEFAULTS["TH2_TSET"])
        self.th2_en.setChecked(True)

    def closeEvent(self, event):
        self.monitor.stop()
        super().closeEvent(event)


def run(ctx):
    """Entry point for GUI plugin."""
    driver = ctx.devices.get("laser", None) if hasattr(ctx, "devices") else None
    dlg = LaserThermalConfigDialog(ctx.main_window, driver=driver)
    return dlg
