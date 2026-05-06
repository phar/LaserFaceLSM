from __future__ import annotations

import time
from dataclasses import dataclass, asdict
from typing import Optional, Dict, Any

from pseudoscpi import *


@dataclass(frozen=True)
class MechStatus:
    # Servos
    s1: int
    s2: int
    s3: int
    s4: int

    # Endstop
    endstop: int

    # Encoder
    rawn: int
    rawl: int
    turns: int
    ext: int

    # Modes / targets
    ext_mode: int
    ext_tgt: int
    raw_mode: int
    raw_tgtn: int

    # Stepper state
    stp: int
    stp_tgt: int
    en: int
    speed: int
    
    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(asdict(self))

class MicroscopeMechanics(PseudoSCPIDevice):
    """
    Drives your Arduino 'Laser Mechanics 1.0' SCPI-ish interface.

    Focus control options:
      - open-loop steps:    FOCUS:POS <steps>
      - closed-loop RAW:    FOCUS:ZEROZ then FOCUS:TGTZ <0..2097151>
      - closed-loop EXT:    FOCUS:EXT <signed64>
      - homing:             FOCUS:HOME

    "At target" check:
      - poll SYST:STAT? and require EN=0 (authoritative settle signal)
    """
    ALLOWED_VIDS = {VID_ARDUINO1, VID_ARDUINO2, VID_CH340}

    default_params = {"SERVO1": 90, "SERVO2": 0, "SERVO3": 45, "SERVO4": 45, "FOCUS": 0}
    limits = {
        "SERVO1": (0, 180),
        "SERVO2": (0, 180),
        "SERVO3": (0, 180),
        "SERVO4": (0, 180),
        "FOCUS": (-10000, 10000),
        "ZSTEP": (1, 4096),
    }
    device_ident = "IDN Laser Mechanics"
    config_file = "mech.conf"

    # ----------------- low-level helpers -----------------

    def _require_connected(self) -> None:
        if not getattr(self, "isconnected", False):
            raise RuntimeError("not connected to device")

    @staticmethod
    def _parse_kv_line(line: str) -> Dict[str, str]:
        # Example:
        # "STAT S1=90 S2=90 ... RAWN=1409963 ... SPEED=250"
        parts = line.strip().split()
        kv: Dict[str, str] = {}
        for p in parts[1:]:
            if "=" in p:
                k, v = p.split("=", 1)
                kv[k] = v
        return kv

    @staticmethod
    def _parse_focus_pos(line: str) -> int:
        # "STEPS 123 TGT 456"
        parts = line.strip().split()
        try:
            return int(parts[parts.index("STEPS") + 1])
        except Exception as e:
            raise ValueError(f"unexpected FOCUS:POS? response: {line!r}") from e

    @staticmethod
    def _parse_focus_ext(line: str) -> Dict[str, int]:
        # "EXT <val> TGT <val> MODE <0/1>"
        parts = line.strip().split()
        try:
            return {
                "EXT": int(parts[parts.index("EXT") + 1]),
                "TGT": int(parts[parts.index("TGT") + 1]),
                "MODE": int(parts[parts.index("MODE") + 1]),
            }
        except Exception as e:
            raise ValueError(f"unexpected FOCUS:EXT? response: {line!r}") from e

    @staticmethod
    def _parse_focus_z(line: str) -> Dict[str, int]:
        # "RAWN=... RAWL=... TURNS=... EXT=..."
        parts = line.strip().split()
        out: Dict[str, int] = {}
        for p in parts:
            if "=" in p:
                k, v = p.split("=", 1)
                out[k] = int(v)
        # RAWN/RAWL/TURNS/EXT expected
        return out

    # ----------------- high-level queries -----------------

    def get_status(self) -> MechStatus:
        self._require_connected()
        ret = self.send_cmd("SYST:STAT?", True)
        kv = self._parse_kv_line(ret)

        def gi(k: str, default: int = 0) -> int:
            try:
                return int(kv.get(k, default))
            except Exception:
                return default

        return MechStatus(
            s1=gi("S1"),
            s2=gi("S2"),
            s3=gi("S3"),
            s4=gi("S4"),
            endstop=gi("ENDSTOP"),
            rawn=gi("RAWN"),
            rawl=gi("RAWL"),
            turns=gi("TURNS"),
            ext=gi("EXT"),
            ext_mode=gi("EXT_MODE"),
            ext_tgt=gi("EXT_TGT"),
            raw_mode=gi("RAW_MODE"),
            raw_tgtn=gi("RAW_TGTN"),
            stp=gi("STP"),
            stp_tgt=gi("STP_TGT"),
            en=gi("EN"),
            speed=gi("SPEED"),
        )

    def get_focus_pos_steps(self) -> int:
        self._require_connected()
        ret = self.send_cmd("FOCUS:POS?", True)
        return self._parse_focus_pos(ret)

    def get_focus_ext(self) -> Dict[str, int]:
        self._require_connected()
        ret = self.send_cmd("FOCUS:EXT?", True)
        return self._parse_focus_ext(ret)

    def get_focus_z(self) -> Dict[str, int]:
        self._require_connected()
        ret = self.send_cmd("FOCUS:Z?", True)
        return self._parse_focus_z(ret)

    def get_focus_tgttgtz(self) -> int:
        self._require_connected()
        ret = self.send_cmd("FOCUS:TGTZ?", True)  # "TGTZ <num>"
        parts = ret.strip().split()
        if len(parts) >= 2 and parts[0] == "TGTZ":
            return int(parts[1])
        raise ValueError(f"unexpected FOCUS:TGTZ? response: {ret!r}")

    # ----------------- servos -----------------

    def set_servo(self, n: int, deg: int) -> None:
        self._require_connected()
        if n not in (1, 2, 3, 4):
            raise ValueError("servo index must be 1..4")
        lo, hi = self.limits[f"SERVO{n}"]
        deg = max(lo, min(hi, int(deg)))
        self.params[f"SERVO{n}"] = deg
        self.send_cmd(f"SERVO{n}:POS {deg}")

    # ----------------- focus commands -----------------

    def set_focus_speed(self, steps_per_sec: float) -> None:
        self._require_connected()
        self.send_cmd(f"FOCUS:SPEED {int(steps_per_sec)}")

    # Open-loop
    def set_focus_steps(self, steps: int) -> None:
        self._require_connected()
        steps = int(steps)
        self.params["FOCUS"] = steps
        self.send_cmd(f"FOCUS:POS {steps}")

    # Closed-loop RAW tick (0..2^21-1, after ZEROZ)
    def set_focus_raw_tick(self, tick: int) -> None:
        self._require_connected()
        tick = int(tick) & ((1 << 21) - 1)
        self.params["TGTZ"] = tick
        self.send_cmd(f"FOCUS:TGTZ {tick}")

    def focus_zeroz(self) -> None:
        self._require_connected()
        self.send_cmd("FOCUS:ZEROZ")

    # Closed-loop EXT (multi-turn absolute)
    def set_focus_ext_target(self, ext_tick: int) -> None:
        self._require_connected()
        self.params["EXTZ"] = ext_tick
        self.send_cmd(f"FOCUS:EXT {int(ext_tick)}")

    def focus_home(self) -> None:
        self._require_connected()
        self.params["FOCUS"] = 0
        self.send_cmd("FOCUS:HOME")

    def focus_stop(self) -> None:
        self._require_connected()
        self.send_cmd("FOCUS:STOP")

    def focus_zero_steps_only(self) -> None:
        self._require_connected()
        self.params["FOCUS"] = 0
        self.send_cmd("FOCUS:ZERO")

    # ----------------- settle / at-target -----------------

    def is_settled(self) -> bool:
        """
        Authoritative settle signal:
          - EN=0 means firmware entered deadband and disabled coils after DISABLE_AFTER_SETTLED_MS.
        """
        st = self.get_status()
        return st.en == 0

    def wait_settled(self, timeout_s: float = 60.0, poll_s: float = 0.05) -> MechStatus:
        """
        Blocks until EN=0 or timeout.
        Returns last status (useful for logging).
        """
        self._require_connected()
        t0 = time.time()
        last = self.get_status()
        while time.time() - t0 < timeout_s:
            if last.en == 0:
                return last
            time.sleep(poll_s)
            last = self.get_status()
        raise TimeoutError(f"focus did not settle within {timeout_s}s (last={last})")

    # ----------------- existing bulk-apply -----------------

    def set_parameters(self) -> None:
        self._require_connected()

        if not hasattr(self, "_last_sent"):
            self._last_sent = {}

        def send_if_changed(key: str, cmd: str, cast=int):
            v = self.params[key]
            v = cast(v) if cast else v
            if self._last_sent.get(key) != v:
                self.send_cmd(f"{cmd} {v}")
                self._last_sent[key] = v

        # FOCUS param in this driver is STEPS. Use open-loop command.
        send_if_changed("FOCUS", "FOCUS:POS", int)

        send_if_changed("SERVO1", "SERVO1:POS", int)
        send_if_changed("SERVO2", "SERVO2:POS", int)
        send_if_changed("SERVO3", "SERVO3:POS", int)
        send_if_changed("SERVO4", "SERVO4:POS", int)
