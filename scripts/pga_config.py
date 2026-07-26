# ./scripts/pga_config.py
#
# Plugin: MCP6S22 programmable gain amplifier configuration.
# Set input channel (0 or 1) and gain, confirm device is connected.
#
MENU_LABEL = "PGA Config"

from PyQt5 import QtWidgets

GAIN_VALUES = [1, 2, 4, 5, 8, 10, 16, 32]


def _to_int(s):
    """Parse an int from a device reply; return None on any failure."""
    try:
        return int(str(s).strip())
    except (TypeError, ValueError, AttributeError):
        return None



class PGAConfigDialog(QtWidgets.QDialog):
    def __init__(self, ctx):
        super().__init__(ctx.main_window)
        self.ctx = ctx
        self.galvo = ctx.devices.get("galvo")

        self.setWindowTitle("MCP6S22 PGA Config")
        self.setMinimumWidth(320)

        root = QtWidgets.QVBoxLayout(self)

        # ---- Status ----
        self.status_lbl = QtWidgets.QLabel("—")
        root.addWidget(self.status_lbl)

        btn_check = QtWidgets.QPushButton("Check Connection (*IDN?)")
        btn_check.clicked.connect(self.on_check)
        root.addWidget(btn_check)

        # ---- Channel ----
        grp = QtWidgets.QGroupBox("PGA Settings")
        form = QtWidgets.QFormLayout(grp)

        self.chan_combo = QtWidgets.QComboBox()
        self.chan_combo.addItems(["CH0", "CH1"])
        form.addRow("Input channel:", self.chan_combo)

        self.gain_combo = QtWidgets.QComboBox()
        for g in GAIN_VALUES:
            self.gain_combo.addItem(f"{g}×", g)
        form.addRow("Gain:", self.gain_combo)

        root.addWidget(grp)

        # ---- Buttons ----
        btn_row = QtWidgets.QHBoxLayout()

        btn_read = QtWidgets.QPushButton("Read Current")
        btn_read.clicked.connect(self.on_read)
        btn_row.addWidget(btn_read)

        btn_apply = QtWidgets.QPushButton("Apply")
        btn_apply.clicked.connect(self.on_apply)
        btn_apply.setDefault(True)
        btn_row.addWidget(btn_apply)

        root.addLayout(btn_row)

        # ---- Virtual offset DAC ----
        off_grp = QtWidgets.QGroupBox("Virtual Offset DAC (MCP4728)")
        off_form = QtWidgets.QFormLayout(off_grp)

        self.dac_status_lbl = QtWidgets.QLabel("—")
        off_form.addRow("DAC:", self.dac_status_lbl)

        self.vofs0_spin = QtWidgets.QSpinBox()
        self.vofs0_spin.setRange(0, 4095)
        off_form.addRow("CH0 offset (0–4095):", self.vofs0_spin)

        self.vofs1_spin = QtWidgets.QSpinBox()
        self.vofs1_spin.setRange(0, 4095)
        off_form.addRow("CH1 offset (0–4095):", self.vofs1_spin)

        off_btn_row = QtWidgets.QHBoxLayout()
        btn_read_off = QtWidgets.QPushButton("Read Offsets")
        btn_read_off.clicked.connect(self.on_read_offsets)
        off_btn_row.addWidget(btn_read_off)

        btn_apply_off = QtWidgets.QPushButton("Apply Offsets")
        btn_apply_off.clicked.connect(self.on_apply_offsets)
        off_btn_row.addWidget(btn_apply_off)

        off_form.addRow(off_btn_row)
        root.addWidget(off_grp)

        self.on_read()
        self.on_read_offsets()

    # ------------------------------------------------------------------ #

    def _connected(self):
        if not self.galvo or not self.galvo.is_connected():
            self.status_lbl.setText("❌ Galvo not connected")
            return False
        return True

    def _query(self, cmd):
        """Send a query, return the stripped reply string, or None on timeout/error.
        Never raises — _read_non_ok_line() raises TimeoutError if the device only
        replies 'OK' (which it skips) or is silent."""
        try:
            r = self.galvo.send_cmd(cmd, expect_reply=True)
            return r.strip() if isinstance(r, str) else None
        except Exception:
            return None

    def _send(self, cmd):
        """Fire-and-forget a set command. Firmware replies 'OK', which
        _read_non_ok_line() would skip (→ timeout), so we do NOT expect a reply;
        the pending 'OK' is flushed by the next command's reset_input_buffer().
        Returns True if the write didn't raise."""
        try:
            self.galvo.send_cmd(cmd, expect_reply=False)
            return True
        except Exception:
            return False

    def on_check(self):
        if not self._connected():
            return
        idn = self._query("*IDN?")
        self.status_lbl.setText(f"✓ {idn}" if idn else "❌ No IDN response")

    def on_read(self):
        if not self._connected():
            return
        ch_i = _to_int(self._query("PGA:CHAN?"))
        if ch_i is not None and 0 <= ch_i < self.chan_combo.count():
            self.chan_combo.setCurrentIndex(ch_i)
        g_i = _to_int(self._query("PGA:GAIN?"))
        if g_i is not None:
            idx = self.gain_combo.findData(g_i)
            if idx >= 0:
                self.gain_combo.setCurrentIndex(idx)
        self.status_lbl.setText(
            f"CH{ch_i if ch_i is not None else '?'}  gain {g_i if g_i is not None else '?'}×"
        )

    def on_apply(self):
        if not self._connected():
            return
        ch   = self.chan_combo.currentIndex()
        gain = self.gain_combo.currentData()
        ok = self._send(f"PGA:CHAN {ch}") and self._send(f"PGA:GAIN {gain}")
        if not ok:
            self.status_lbl.setText("❌ Send error")
            return
        # Confirm by reading back the actual device state.
        self.on_read()

    def on_read_offsets(self):
        if not self._connected():
            return
        # VOFS:DAC? replies "1"/"0" (Gen2 fw). Older fw replied "OK"/"ERR": "OK"
        # is skipped by _read_non_ok_line → timeout → None → shown as "Unknown".
        dac = (self._query("VOFS:DAC?") or "")
        if dac in ("1", "OK"):
            self.dac_status_lbl.setText("✓ Found")
        elif dac in ("0", "ERR"):
            self.dac_status_lbl.setText("❌ Not found")
        else:
            self.dac_status_lbl.setText("？ Unknown (no reply)")
        v0_i = _to_int(self._query("VOFS:0?"))
        if v0_i is not None:
            self.vofs0_spin.setValue(max(0, min(4095, v0_i)))
        v1_i = _to_int(self._query("VOFS:1?"))
        if v1_i is not None:
            self.vofs1_spin.setValue(max(0, min(4095, v1_i)))

    def on_apply_offsets(self):
        if not self._connected():
            return
        ok = (self._send(f"VOFS:0 {self.vofs0_spin.value()}")
              and self._send(f"VOFS:1 {self.vofs1_spin.value()}"))
        self.status_lbl.setText("✓ Offsets applied" if ok else "❌ Offset send error")


def run(ctx):
    """Plugin entry point. GUI contract: run(ctx) -> QDialog/QWidget/None."""
    return PGAConfigDialog(ctx)
