from __future__ import annotations

import json
import time
from dataclasses import dataclass, asdict
from typing import Dict, Any, Optional, List

from pseudoscpi import *


# ----------------- dataclasses -----------------


@dataclass(frozen=True)
class LaserChannelStatus:
    index: int          # 1..4
    enabled: bool       # logical enable (ENAB)
    target_ma: float    # configured target current
    ramp_ms: int        # configured ramp time
    ramp_ma: float      # current ramped value (STAT)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class LaserStatus:
    armed: bool
    channels: Dict[int, LaserChannelStatus]  # keyed by 1..4
    raw_conf: str
    raw_stat: str

    def to_dict(self) -> dict:
        return {
            "armed": self.armed,
            "channels": {k: v.to_dict() for k, v in self.channels.items()},
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict())


# ----------------- driver -----------------


class LaserDriver(PseudoSCPIDevice):
    """
    Driver for the 'LASER-DRIVER,MCP4728,FW1.0' SCPI-ish laser current source.

    SCPI interface (firmware):

      Identification:
        *IDN?
        :IDN?

      Global:
        :ARM?          -> "0" or "1"
        :ARM 0|1       -> disarm/arm, clears enables on ARM 1, zeroes outputs on ARM 0
        :CONF?         -> global + per-channel config
        :STAT?         -> per-channel live ramp state
        :SAVE          -> save current config to MCP4728 EEPROM
        :LOAD          -> load from MCP4728 EEPROM (but keep outputs off)
        :I2C:SCAN?     -> dump detected I2C addresses
        :MCP?          -> dump DAC/EEPROM codes

      Per-channel (n = 1..4):
        :CHANn:ENAB 0|1
        :CHANn:SET:MA <float>
        :CHANn:RAMP <ms>

    Typical sequence:

      dev = LaserDriver(...)
      dev.connect()
      dev.arm(False)            # ensure off
      dev.set_channel_ma(1, 10) # 10 mA
      dev.set_channel_enabled(1, True)
      dev.arm(True)             # ARM 1, then CHAN1:ENAB 1 again
      ...
      stat = dev.get_status()
    """
    ALLOWED_VIDS = {VID_RP2040}

    # These are used by PseudoSCPIDevice machinery
    default_params: Dict[str, Any] = {
        "CH1_MA": 20.0,
        "CH2_MA": 0.0,
        "CH3_MA": 0.0,
        "CH4_MA": 0.0,
        "CH1_EN": 0,
        "CH2_EN": 0,
        "CH3_EN": 0,
        "CH4_EN": 0,
        "CH1_RAMP": 500,
        "CH2_RAMP": 500,
        "CH3_RAMP": 500,
        "CH4_RAMP": 500,
        "CH1_LABEL": "650nM",
        "CH2_LABEL": "1064nM",
        "CH3_LABEL": "N/C",
        "CH4_LABEL": "N/C",
    }

    # Simple safety limits (adjust if you tighten I_SOFT_MAX_MA in firmware)
    limits: Dict[str, Any] = {
        "CH1_MA": (0.0, 100.0),
        "CH2_MA": (0.0, 100.0),
        "CH3_MA": (0.0, 100.0),
        "CH4_MA": (0.0, 100.0),
        "CH1_RAMP": (0, 60000),
        "CH2_RAMP": (0, 60000),
        "CH3_RAMP": (0, 60000),
        "CH4_RAMP": (0, 60000),
    }

    # Used by whatever discovery / config layer you have
    device_ident: str = "LASER-DRIVER,FW1.0"
    config_file: str = "laser_driver.conf"

    # ----------------- low-level helpers -----------------

    def _require_connected(self) -> None:
        if not getattr(self, "isconnected", False):
            raise RuntimeError("not connected to device")

    @staticmethod
    def _parse_conf(conf_text: str) -> Dict[str, Any]:
        """
        Parse :CONF? output.

        Expected shape:

          ARM=0 RSENSE=2.390 VREFSCALE=0.0909 IMAX=136.12
          CH1 EN=1 TGT=25.000mA RAMPMS=500
          CH2 EN=0 TGT=0.000mA RAMPMS=500
          ...

        Returns:
          {
            "ARM": 0/1,
            "global": { "RSENSE": float, "VREFSCALE": float, "IMAX": float },
            "channels": {
                1: {"EN": int, "TGT_MA": float, "RAMPMS": int},
                ...
            }
          }
        """
        out: Dict[str, Any] = {"ARM": 0, "global": {}, "channels": {}}
        lines = [ln for ln in conf_text.strip().splitlines() if ln.strip()]
        if not lines:
            return out

        # First line: global
        global_tokens = lines[0].strip().split()
        for tok in global_tokens:
            if "=" not in tok:
                continue
            k, v = tok.split("=", 1)
            if k == "ARM":
                try:
                    out["ARM"] = int(v)
                except Exception:
                    out["ARM"] = 0
            else:
                try:
                    out["global"][k] = float(v)
                except Exception:
                    out["global"][k] = v

        # Per-channel lines
        for ln in lines[1:]:
            parts = ln.strip().split()
            if not parts:
                continue
            if not parts[0].startswith("CH"):
                continue
            try:
                ch_idx = int(parts[0][2:])
            except Exception:
                continue

            chan_info: Dict[str, Any] = {"EN": 0, "TGT_MA": 0.0, "RAMPMS": 0}

            for tok in parts[1:]:
                if "=" not in tok:
                    continue
                k, v = tok.split("=", 1)
                if k == "EN":
                    try:
                        chan_info["EN"] = int(v)
                    except Exception:
                        chan_info["EN"] = 0
                elif k == "TGT":
                    # strip trailing "mA" if present
                    if v.endswith("mA"):
                        v = v[:-2]
                    try:
                        chan_info["TGT_MA"] = float(v)
                    except Exception:
                        chan_info["TGT_MA"] = 0.0
                elif k in ("RAMPMS", "RAMP"):
                    try:
                        chan_info["RAMPMS"] = int(v)
                    except Exception:
                        chan_info["RAMPMS"] = 0

            out["channels"][ch_idx] = chan_info

        return out

    @staticmethod
    def _parse_stat(stat_text: str) -> Dict[int, Dict[str, Any]]:
        """
        Parse :STAT? output.

        Expected shape:

          CH1 EN=1 RAMP=12.345mA
          CH2 EN=0 RAMP=0.000mA
          ...

        Returns:
          {
            1: {"EN": int, "RAMP_MA": float},
            ...
          }
        """
        out: Dict[int, Dict[str, Any]] = {}
        lines = [ln for ln in stat_text.strip().splitlines() if ln.strip()]

        for ln in lines:
            parts = ln.strip().split()
            if not parts:
                continue
            if not parts[0].startswith("CH"):
                continue
            try:
                ch_idx = int(parts[0][2:])
            except Exception:
                continue

            info: Dict[str, Any] = {"EN": 0, "RAMP_MA": 0.0}

            for tok in parts[1:]:
                if "=" not in tok:
                    continue
                k, v = tok.split("=", 1)
                if k == "EN":
                    try:
                        info["EN"] = int(v)
                    except Exception:
                        info["EN"] = 0
                elif k == "RAMP":
                    if v.endswith("mA"):
                        v = v[:-2]
                    try:
                        info["RAMP_MA"] = float(v)
                    except Exception:
                        info["RAMP_MA"] = 0.0

            out[ch_idx] = info

        return out

    # ----------------- high-level queries -----------------

    def get_status(self) -> LaserStatus:
        """
        Query :CONF? and :STAT? and merge into a structured LaserStatus.
        """
        self._require_connected()
        conf = self.send_cmd(":CONF?", True)
        stat = self.send_cmd(":STAT?", True)

        conf_parsed = self._parse_conf(conf)
        stat_parsed = self._parse_stat(stat)

        armed = bool(conf_parsed.get("ARM", 0))
        channels: Dict[int, LaserChannelStatus] = {}

        for ch_idx in range(1, 5):
            c_conf = conf_parsed.get("channels", {}).get(ch_idx, {})
            c_stat = stat_parsed.get(ch_idx, {})

            enabled_conf = int(c_conf.get("EN", 0))
            enabled_stat = int(c_stat.get("EN", enabled_conf))
            enabled = bool(enabled_stat)

            tgt_ma = float(c_conf.get("TGT_MA", 0.0))
            ramp_ms = int(c_conf.get("RAMPMS", 0))
            ramp_ma = float(c_stat.get("RAMP_MA", 0.0))

            channels[ch_idx] = LaserChannelStatus(
                index=ch_idx,
                enabled=enabled,
                target_ma=tgt_ma,
                ramp_ms=ramp_ms,
                ramp_ma=ramp_ma,
            )

        return LaserStatus(
            armed=armed,
            channels=channels,
            raw_conf=conf,
            raw_stat=stat,
        )


    def connect(self, port=None):
        super().connect(port)
        # IDN format: LASER-DRIVER,FW1.0,MCP=OK
        s = (self.ident or "").strip()
        parts = [p.strip() for p in s.split(",") if p.strip()]
        self.mcp_ok = None
        for p in parts:
            up = p.upper()
            if up.startswith("MCP="):
                self.mcp_ok = (up == "MCP=OK")
                break
        if self.mcp_ok is False:
            raise RuntimeError("Device reports MCP=MISS (no DAC present)")
            
    def is_armed(self) -> bool:
        self._require_connected()
        ret = self.send_cmd(":ARM?", True).strip()
        return ret == "1"

    # ----------------- global control -----------------

    def arm(self, on: bool = True) -> None:
        """
        ARM 1:
          - arms globally
          - clears ENAB for all channels
          - zeroes outputs, ramps start from 0
        ARM 0:
          - disarms
          - clears ENAB
          - zeroes outputs
        """
        self._require_connected()
        val = 1 if on else 0
        self.send_cmd(f":ARM {val}")

    def load_from_eeprom(self) -> None:
        """
        :LOAD config from MCP4728 EEPROM, but keep outputs off.
        """
        self._require_connected()
        self.send_cmd(":LOAD")

    def save_to_eeprom(self) -> None:
        """
        :SAVE current config to MCP4728 EEPROM.
        """
        self._require_connected()
        self.send_cmd(":SAVE")

    def i2c_scan(self) -> List[str]:
        """
        :I2C:SCAN? -> returns list of address strings like '0x60'.
        """
        self._require_connected()
        ret = self.send_cmd(":I2C:SCAN?", True)
        addrs: List[str] = []
        for ln in ret.strip().splitlines():
            ln = ln.strip()
            if ln:
                addrs.append(ln)
        return addrs

    # ----------------- per-channel control -----------------

    def _check_channel(self, n: int) -> int:
        if n not in (1, 2, 3, 4):
            raise ValueError("channel index must be 1..4")
        return n

    def set_channel_enabled(self, n: int, enabled: bool = True) -> None:
        """
        :CHANn:ENAB 0|1
        Note: after ARM 1, all channels start disabled and must be re-enabled.
        """
        self._require_connected()
        n = self._check_channel(n)
        v = 1 if enabled else 0
        self.params[f"CH{n}_EN"] = v
        self.send_cmd(f":CHAN{n}:ENAB {v}")

    def set_channel_ma(self, n: int, ma: float) -> None:
        """
        :CHANn:SET:MA <float>
        """
        self._require_connected()
        n = self._check_channel(n)
        lo, hi = self.limits[f"CH{n}_MA"]
        val = float(ma)
        if val < lo:
            val = lo
        if val > hi:
            val = hi
        self.params[f"CH{n}_MA"] = val
        self.send_cmd(f":CHAN{n}:SET:MA {val:.6f}")

    def set_channel_ramp_ms(self, n: int, ramp_ms: int) -> None:
        """
        :CHANn:RAMP <ms>
        """
        self._require_connected()
        n = self._check_channel(n)
        lo, hi = self.limits[f"CH{n}_RAMP"]
        ms = int(ramp_ms)
        if ms < lo:
            ms = lo
        if ms > hi:
            ms = hi
        self.params[f"CH{n}_RAMP"] = ms
        self.send_cmd(f":CHAN{n}:RAMP {ms}")

    # ----------------- bulk-apply -----------------

    def set_parameters(self) -> None:
        """
        Bulk-apply params from self.params using the SCPI interface.

        Keys honored (from default_params):
          - CHn_MA   -> :CHANn:SET:MA
          - CHn_EN   -> :CHANn:ENAB
          - CHn_RAMP -> :CHANn:RAMP
        """
        self._require_connected()

        if not hasattr(self, "_last_sent"):
            self._last_sent: Dict[str, Any] = {}

        def send_if_changed(key: str, cmd: str, cast=None):
            if key not in self.params:
                return
            v = self.params[key]
            if cast is not None:
                v = cast(v)
            if self._last_sent.get(key) != v:
                self.send_cmd(f"{cmd} {v}")
                self._last_sent[key] = v

        for n in (1, 2, 3, 4):
            send_if_changed(f"CH{n}_MA",   f":CHAN{n}:SET:MA", float)
            send_if_changed(f"CH{n}_EN",   f":CHAN{n}:ENAB",   int)
            send_if_changed(f"CH{n}_RAMP", f":CHAN{n}:RAMP",   int)
