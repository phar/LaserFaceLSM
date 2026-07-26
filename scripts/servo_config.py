"""
Servo Configuration

Configure servo labels, default positions, and min/max limits.
Settings are saved to mech_servo.conf and applied on next connect.

Callable from the GUI via Tools menu.
"""

MENU_LABEL = "Servo Configuration"

import json
import os
from PyQt5 import QtWidgets, QtCore

CONFIG_FILE = "mech_servo.conf"

SERVO_NAMES = ["SERVO1", "SERVO2", "SERVO3", "SERVO4"]

DEFAULTS = {
    "SERVO1_LABEL": "Pol 1",
    "SERVO2_LABEL": "Pol 2",
    "SERVO3_LABEL": "λ/2",
    "SERVO4_LABEL": "λ/4",
    "SERVO1_DEFAULT": 90,
    "SERVO2_DEFAULT": 0,
    "SERVO3_DEFAULT": 45,
    "SERVO4_DEFAULT": 45,
    "SERVO1_MIN": 0,
    "SERVO1_MAX": 180,
    "SERVO2_MIN": 0,
    "SERVO2_MAX": 180,
    "SERVO3_MIN": 0,
    "SERVO3_MAX": 180,
    "SERVO4_MIN": 0,
    "SERVO4_MAX": 180,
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


class ServoConfigDialog(QtWidgets.QDialog):
    def __init__(self, parent=None, mech=None):
        super().__init__(parent)
        self.setWindowTitle("Servo Configuration")
        self.setMinimumWidth(420)
        self.mech = mech
        self.cfg = load_config()

        layout = QtWidgets.QVBoxLayout(self)
        self.rows = {}

        for i, name in enumerate(SERVO_NAMES, 1):
            grp = QtWidgets.QGroupBox(f"Servo {i}")
            gl = QtWidgets.QFormLayout(grp)

            label = QtWidgets.QLineEdit(self.cfg.get(f"{name}_LABEL", f"Servo {i}"))

            default = QtWidgets.QSpinBox()
            default.setRange(0, 180)
            default.setSuffix("°")
            default.setValue(self.cfg.get(f"{name}_DEFAULT", 90))

            lo = QtWidgets.QSpinBox()
            lo.setRange(0, 180)
            lo.setSuffix("°")
            lo.setValue(self.cfg.get(f"{name}_MIN", 0))

            hi = QtWidgets.QSpinBox()
            hi.setRange(0, 180)
            hi.setSuffix("°")
            hi.setValue(self.cfg.get(f"{name}_MAX", 180))

            gl.addRow("Label:", label)
            gl.addRow("Default position:", default)
            gl.addRow("Min:", lo)
            gl.addRow("Max:", hi)

            self.rows[name] = {"label": label, "default": default, "min": lo, "max": hi}
            layout.addWidget(grp)

        # Buttons
        btn_row = QtWidgets.QHBoxLayout()
        reset_btn = QtWidgets.QPushButton("Reset Defaults")
        reset_btn.clicked.connect(self.on_reset)
        cancel_btn = QtWidgets.QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        save_btn = QtWidgets.QPushButton("Save & Apply")
        save_btn.clicked.connect(self.on_save)
        save_btn.setDefault(True)
        btn_row.addWidget(reset_btn)
        btn_row.addStretch()
        btn_row.addWidget(cancel_btn)
        btn_row.addWidget(save_btn)
        layout.addLayout(btn_row)

    def _gather(self):
        for name in SERVO_NAMES:
            r = self.rows[name]
            self.cfg[f"{name}_LABEL"] = r["label"].text()
            self.cfg[f"{name}_DEFAULT"] = r["default"].value()
            self.cfg[f"{name}_MIN"] = r["min"].value()
            self.cfg[f"{name}_MAX"] = r["max"].value()

    def on_save(self):
        self._gather()
        save_config(self.cfg)
        # Apply to live mech driver if connected
        if self.mech and self.mech.is_connected():
            for i, name in enumerate(SERVO_NAMES, 1):
                self.mech.limits[name] = (self.cfg[f"{name}_MIN"], self.cfg[f"{name}_MAX"])
                self.mech.default_params[name] = self.cfg[f"{name}_DEFAULT"]
        self.accept()

    def on_reset(self):
        for i, name in enumerate(SERVO_NAMES, 1):
            r = self.rows[name]
            r["label"].setText(DEFAULTS[f"{name}_LABEL"])
            r["default"].setValue(DEFAULTS[f"{name}_DEFAULT"])
            r["min"].setValue(DEFAULTS[f"{name}_MIN"])
            r["max"].setValue(DEFAULTS[f"{name}_MAX"])


def apply_config_to_mech(mech):
    """Call this on mech connect to apply saved servo config."""
    cfg = load_config()
    for name in SERVO_NAMES:
        mech.limits[name] = (cfg[f"{name}_MIN"], cfg[f"{name}_MAX"])
        mech.default_params[name] = cfg[f"{name}_DEFAULT"]
    return cfg


def run(ctx):
    mech = ctx.devices.get("mech", None) if hasattr(ctx, "devices") else None
    dlg = ServoConfigDialog(ctx.main_window, mech=mech)
    return dlg
