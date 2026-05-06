"""
Combined Laser + Thermal driver for LASER-THERMAL-NANO firmware.

Unified SCPI command set:
  LASER:ARM 1, LASER:CH1:MA 20, LASER:CH1:EN 1, etc.
  THERM:CH1:T?, THERM:CH1:TSET 15, THERM:CH1:ON, etc.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict, field
from typing import Dict, Any, Optional

from pseudoscpi import PseudoSCPIDevice, VID_ARDUINO1, VID_ARDUINO2, VID_CH340


@dataclass(frozen=True)
class LaserChannelStatus:
    index: int
    enabled: bool
    target_ma: float
    ramp_ms: int
    ramp_ma: float

    def to_dict(self): return asdict(self)


@dataclass(frozen=True)
class ThermChannelStatus:
    index: int
    enabled: bool
    temp_c: Optional[float]
    setpoint_c: float
    tolerance_c: float
    kp: float
    ki: float
    cool_pct: float
    led: bool

    def to_dict(self): return asdict(self)


@dataclass(frozen=True)
class DeviceStatus:
    laser_armed: bool
    mcp_ok: bool
    laser_channels: Dict[int, LaserChannelStatus]
    therm_channels: Dict[int, ThermChannelStatus]

    def to_dict(self):
        return {
            "laser_armed": self.laser_armed,
            "mcp_ok": self.mcp_ok,
            "laser": {k: v.to_dict() for k, v in self.laser_channels.items()},
            "therm": {k: v.to_dict() for k, v in self.therm_channels.items()},
        }

    def to_json(self): return json.dumps(self.to_dict())


class LaserThermalDriver(PseudoSCPIDevice):
    """Driver for the combined LASER-THERMAL-NANO device."""

    ALLOWED_VIDS = {VID_ARDUINO1, VID_ARDUINO2, VID_CH340}
    device_ident = "LASER-THERMAL-NANO"
    config_file = "laser_thermal.conf"

    default_params: Dict[str, Any] = {
        "CH1_MA": 20.0, "CH2_MA": 0.0, "CH3_MA": 0.0, "CH4_MA": 0.0,
        "CH1_EN": 0, "CH2_EN": 0, "CH3_EN": 0, "CH4_EN": 0,
        "CH1_RAMP": 500, "CH2_RAMP": 500, "CH3_RAMP": 500, "CH4_RAMP": 500,
        "CH1_LABEL": "650nM", "CH2_LABEL": "1064nM", "CH3_LABEL": "N/C", "CH4_LABEL": "N/C",
        "TH1_TSET": 15.0, "TH2_TSET": -17.0,
        "TH1_EN": 1, "TH2_EN": 1,
    }

    limits: Dict[str, Any] = {
        "CH1_MA": (0.0, 100.0), "CH2_MA": (0.0, 100.0),
        "CH3_MA": (0.0, 100.0), "CH4_MA": (0.0, 100.0),
        "CH1_RAMP": (0, 60000), "CH2_RAMP": (0, 60000),
        "CH3_RAMP": (0, 60000), "CH4_RAMP": (0, 60000),
    }

    def __init__(self, port=None, baud=500000, timeout=1.0):
        super().__init__(port, baud=baud, timeout=timeout)
        self.mcp_ok = None

    def connect(self, port=None):
        super().connect(port)
        idn = (self.ident or "").strip()
        self.mcp_ok = "MCP=OK" in idn.upper()

    # ---- Laser commands ----

    def laser_arm(self, on=True):
        self.send_cmd(f"LASER:ARM {1 if on else 0}")

    def laser_is_armed(self):
        return self.send_cmd("LASER:ARM?", True).strip() == "1"

    def laser_set_ma(self, ch, ma):
        n = self._check_laser_ch(ch)
        lo, hi = self.limits[f"CH{n}_MA"]
        ma = max(lo, min(hi, float(ma)))
        self.params[f"CH{n}_MA"] = ma
        self.send_cmd(f"LASER:CH{n}:MA {ma:.6f}")

    def laser_get_ma(self, ch):
        n = self._check_laser_ch(ch)
        return float(self.send_cmd(f"LASER:CH{n}:MA?", True).strip())

    def laser_set_enabled(self, ch, en=True):
        n = self._check_laser_ch(ch)
        self.params[f"CH{n}_EN"] = 1 if en else 0
        self.send_cmd(f"LASER:CH{n}:EN {1 if en else 0}")

    def laser_get_enabled(self, ch):
        n = self._check_laser_ch(ch)
        return self.send_cmd(f"LASER:CH{n}:EN?", True).strip() == "1"

    def laser_set_ramp(self, ch, ms):
        n = self._check_laser_ch(ch)
        lo, hi = self.limits[f"CH{n}_RAMP"]
        ms = max(lo, min(hi, int(ms)))
        self.params[f"CH{n}_RAMP"] = ms
        self.send_cmd(f"LASER:CH{n}:RAMP {ms}")

    def laser_get_ramp_ma(self, ch):
        n = self._check_laser_ch(ch)
        return float(self.send_cmd(f"LASER:CH{n}:RAMP:MA?", True).strip())

    def laser_conf(self):
        return self.send_cmd("LASER:CONF?", True)

    def laser_stat(self):
        return self.send_cmd("LASER:STAT?", True)

    # ---- Thermal commands ----

    def therm_get_temp(self, ch):
        n = self._check_therm_ch(ch)
        r = self.send_cmd(f"THERM:CH{n}:T?", True).strip()
        return None if r == "NAN" else float(r)

    def therm_set_setpoint(self, ch, temp_c):
        n = self._check_therm_ch(ch)
        self.params[f"TH{n}_TSET"] = float(temp_c)
        self.send_cmd(f"THERM:CH{n}:TSET {temp_c:.3f}")

    def therm_get_setpoint(self, ch):
        n = self._check_therm_ch(ch)
        return float(self.send_cmd(f"THERM:CH{n}:TSET?", True).strip())

    def therm_set_tolerance(self, ch, tol):
        n = self._check_therm_ch(ch)
        self.send_cmd(f"THERM:CH{n}:TOL {tol:.3f}")

    def therm_set_kp(self, ch, kp):
        n = self._check_therm_ch(ch)
        self.send_cmd(f"THERM:CH{n}:KP {kp:.6f}")

    def therm_set_ki(self, ch, ki):
        n = self._check_therm_ch(ch)
        self.send_cmd(f"THERM:CH{n}:KI {ki:.6f}")

    def therm_enable(self, ch, on=True):
        n = self._check_therm_ch(ch)
        self.params[f"TH{n}_EN"] = 1 if on else 0
        self.send_cmd(f"THERM:CH{n}:{'ON' if on else 'OFF'}")

    def therm_is_enabled(self, ch):
        n = self._check_therm_ch(ch)
        return self.send_cmd(f"THERM:CH{n}:EN?", True).strip() == "1"

    # ---- Bulk apply ----

    def set_parameters(self):
        """Apply all params to device."""
        if not hasattr(self, "_last_sent"):
            self._last_sent = {}

        def send_if_changed(key, cmd, cast=None):
            if key not in self.params: return
            v = cast(self.params[key]) if cast else self.params[key]
            if self._last_sent.get(key) != v:
                self.send_cmd(f"{cmd} {v}")
                self._last_sent[key] = v

        for n in (1, 2, 3, 4):
            send_if_changed(f"CH{n}_MA",   f"LASER:CH{n}:MA",   float)
            send_if_changed(f"CH{n}_EN",   f"LASER:CH{n}:EN",   int)
            send_if_changed(f"CH{n}_RAMP", f"LASER:CH{n}:RAMP", int)

        for n in (1, 2):
            send_if_changed(f"TH{n}_TSET", f"THERM:CH{n}:TSET", float)
            send_if_changed(f"TH{n}_EN",   f"THERM:CH{n}:{'ON' if self.params.get(f'TH{n}_EN') else 'OFF'}", None)

    # ---- Helpers ----

    @staticmethod
    def _check_laser_ch(n):
        if n not in (1, 2, 3, 4): raise ValueError("laser channel must be 1..4")
        return n

    @staticmethod
    def _check_therm_ch(n):
        if n not in (1, 2): raise ValueError("thermal channel must be 1..2")
        return n
