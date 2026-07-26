INTEG_MODE_SUM  = "SUM"
INTEG_MODE_MEAN = "MEAN"
import struct
HEADER_BYTE = 0xF0
import numpy as np


from pseudoscpi import *

TAG_HEADER = 0xF0
TAG_RANGE  = 0xE0
TAG_END    = 0xF1

class GalvoOptics(PseudoSCPIDevice):
    #	params = {"XCENTER":0,"YCENTER":0, "XMIN":18500, "XMAX":17000, "YMIN":4000, "YMAX":4000,"XSTEP":40, "YSTEP":40, "DWELL":20, "INTEGRATION_MODE":INTEG_MODE_MEAN}
    ALLOWED_VIDS = {VID_RP2040}

    default_params = {"PITCH": (40,40), "XCENTER": 18500, "YCENTER": 16000, "XMIN": 0, "XMAX": 0, "YMIN": 0, "YMAX": 0, "XSIZE": 5000, "YSIZE": 5000, "XSTEP": 40, "YSTEP": 40, "DWELL": 20, "INTEGRATION_MODE": "SUM", "LASER": 0, "MOD_FREQ": 4000, "MOD_WAVE": "SQUARE1", "MOD_EN": 0, "SCAN_CHANNELS": 1}
    limits =  {"XCENTER":(0,65535),"YCENTER":(0,65535),"XMIN":(0,65535), "XMAX":(0,65535), "YMIN":(0,65535), "YMAX":(0,65535), "XSIZE":(0,65535),"YSIZE":(0,65535),"XSTEP":(1,100), "YSTEP":(1,100), "PITCH":((1,100),(1,100)), "DWELL":(0,10000), "INTEGRATION_MODE":["SUM","MEAN"],"LASER":["ON","OFF"], "MOD_FREQ":(0,1000000), "MOD_WAVE":["SINE","TRIANGLE","SQUARE1","SQUARE2"], "SCAN_CHANNELS":(1,7)}
    continuous_active = False
    update_every = 4
    # Substring-matched against *IDN?. Use the family prefix so this matches both
    # Gen1 ("Galvo Optics 1.0") and Gen2 ("Galvo Optics Gen2 1.0,(DDS=...)").
    device_ident = "Galvo Optics"
    config_file = "optics.conf"
    roi_lock = threading.Lock()
    param_lock = threading.Lock()


    def _compute_min_max_from_center_size(self, xc: int, xs: int, yc: int, ys: int):
        xs = max(1, int(xs))
        ys = max(1, int(ys))

        xmin = int(xc) - xs // 2
        xmax = xmin + xs
        ymin = int(yc) - ys // 2
        ymax = ymin + ys

        if xmin < 0:
            xmax -= xmin
            xmin = 0
        if ymin < 0:
            ymax -= ymin
            ymin = 0
        if xmax > 65535:
            shift = xmax - 65535
            xmin -= shift
            xmax -= shift
            if xmin < 0:
                xmin = 0
        if ymax > 65535:
            shift = ymax - 65535
            ymin -= shift
            ymax -= shift
            if ymin < 0:
                ymin = 0

        return xmin, xmax, ymin, ymax
        

    def _read_exact(self, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = self.ser.read(n - len(buf))
            if not chunk:
                raise RuntimeError(f"Serial timeout, needed {n} bytes, got {len(buf)}")
            buf.extend(chunk)
        return bytes(buf)

    def _sync_to_header(self):
        while True:
            b = self.ser.read(1)
            if not b:
                raise RuntimeError("Serial timeout while waiting for header")
            if b[0] == HEADER_BYTE:
                return


    def abort(self):
        self._abort_requested = True
        self.send_cmd("ABORT")
        
    #	def continuous_scan(self):
    #		self.continuous_active = True
    #		self.send_cmd("SCAN:CONT ON")

    def beam_align_mode(self, enable):
        self.beam_align = True
        self.send_cmd(f"SCAN:CENTER {enable}")

    def single_scan(self, progress_signal=None, final_signal=None, percent=None):
        self._abort_requested = False
        self.send_cmd("SCAN:ONCE")
        gen = self.read_frame_incremental()

        frame, w, h, rows_filled = next(gen)
        if progress_signal:
            progress_signal.emit(frame.copy(), w, h, rows_filled)

        counter = 0
        for frame, w, h, rows_filled in gen:
            if (rows_filled % self.update_every != 0) and (rows_filled != h):
                continue

            if progress_signal and ((counter) % 10) == 0:
                progress_signal.emit(frame, w, h, rows_filled)

            if percent and ((counter) % 10):
                percent.emit((rows_filled / h) * 100)

            counter += 1

        if progress_signal is not None:
            progress_signal.emit(frame.copy(), w, h, rows_filled)

        if final_signal is not None:
            final_signal.emit(frame.copy(), w, h)
            
        return (frame,w,h)

    def set_parameters(self, params=None):
        with self.param_lock:
            if params is None:
                params = self.params

            # stride (galvo units per sample)
            params["XSTEP"], params["YSTEP"] = map(int, params["PITCH"])

            # XSIZE/YSIZE are SPAN in galvo units (not pixels)
            params["XMIN"], params["XMAX"], params["YMIN"], params["YMAX"] = \
                self._compute_min_max_from_center_size(
                    params["XCENTER"],
                    int(params["XSIZE"]),
                    params["YCENTER"],
                    int(params["YSIZE"]),
                )

            if not self.isconnected:
                return

            if not hasattr(self, "_last_sent"):
                self._last_sent = {}

            def send_if_changed(key: str, cmd: str, cast=int):
                v = cast(params[key]) if cast else params[key]
                if self._last_sent.get(key) != v:
                    self.send_cmd(f"{cmd} {v}")
                    self._last_sent[key] = v

            dbg = bool(self.debug)
            if self._last_sent.get("_SCAN_DEBUG") != dbg:
                self.send_cmd("SCAN:DEBUG ON" if dbg else "SCAN:DEBUG OFF")
                self._last_sent["_SCAN_DEBUG"] = dbg

            send_if_changed("XMIN", "XMIN", int)
            send_if_changed("XMAX", "XMAX", int)
            send_if_changed("YMIN", "YMIN", int)
            send_if_changed("YMAX", "YMAX", int)
            send_if_changed("XSTEP", "XSTEP", int)
            send_if_changed("YSTEP", "YSTEP", int)
            send_if_changed("DWELL", "DWELL", int)
            send_if_changed("INTEGRATION_MODE", "INTEG:MODE", str)
            send_if_changed("LASER", "LASER:MODE", str)
            send_if_changed("MOD_FREQ", "MOD:FREQ", int)
            send_if_changed("MOD_WAVE", "MOD:WAVE", str)
            # MOD_EN uses MOD:ON / MOD:OFF, not MOD:EN <val>
            mod_en = int(params.get("MOD_EN", 0))
            if self._last_sent.get("MOD_EN") != mod_en:
                self.send_cmd("MOD:ON" if mod_en else "MOD:OFF")
                self._last_sent["MOD_EN"] = mod_en
            send_if_changed("SCAN_CHANNELS", "SCAN:CHAN", int)


    def read_frame_incremental(self):
        """
        Incremental frame reader for single/multi-channel mode.
        Header: 0xF0 + width(u16) + height(u16) + nChannels(u8)
        Yields (frames, width, height, rows_filled)
        frames is dict keyed by channel index: {0: array, 1: array, ...}
        For single-channel, also yields as before for compat.
        """
        self.mutex_lock.acquire()
        self._sync_to_header()
        header = self._read_exact(5)
        width, height = struct.unpack("<HH", header[:4])
        n_ch = header[4]
        if n_ch < 1 or n_ch > 3:
            n_ch = 1

        frames = {}
        # Read mask directly from device params (not worker copy) for accuracy
        mask = getattr(self, 'params', {}).get("SCAN_CHANNELS", 1)
        ch_indices = [i for i in range(3) if mask & (1 << i)]
        if len(ch_indices) != n_ch:
            ch_indices = list(range(n_ch))

        for idx in ch_indices:
            # Seed with previous frame to avoid black flash during live update
            prev = getattr(self, '_last_frames', {}).get(idx)
            if prev is not None and prev.shape == (height, width):
                frames[idx] = prev.copy()
            else:
                frames[idx] = np.zeros((height, width), dtype=np.uint16)

        for row in range(height):
            row_bytes = self._read_exact(width * n_ch * 2)
            row_data = np.frombuffer(row_bytes, dtype="<u2")
            for ci, idx in enumerate(ch_indices):
                frames[idx][row, :] = row_data[ci::n_ch]
            yield frames[ch_indices[0]], width, height, row + 1

        self._last_frames = frames
        self._last_n_channels = n_ch
        self._last_ch_indices = ch_indices
        # Consume the 0xF1 end-of-frame marker
        old_to = self.ser.timeout
        self.ser.timeout = 0.001
        self.ser.read(1)
        self.ser.timeout = old_to
        self.mutex_lock.release()

    def laser_state(self,state):
        if state in self.limits["LASER"]:
            self.params["LASER"] = state
            self.send_cmd(f"LASER:MODE {self.params.get('LASER')}")
        else:
            raise RuntimeError("bad laser state requested")


    def read_glitch_ranges_incremental(self, heartbeat_s: float = 0.25):
        """
        Yields (ranges, width, height, done)

        - Blocks to acquire header (0xF0 + w/h).
        - After header, does NOT block forever:
            if no bytes arrive for heartbeat_s, yields a heartbeat step with done=False.
        - Parses:
            0xE0 + u32 start + u32 end
            0xF1 end-of-stream
        """
        self.mutex_lock.acquire()
        try:
            # --- sync to header (blocking as before) ---
            self._sync_to_header()
            header = self._read_exact(4)
            width, height = struct.unpack("<HH", header)

            ranges = []

            # --- after header: heartbeat mode ---
            old_timeout = self.ser.timeout
            self.ser.timeout = heartbeat_s

            try:
                while True:
                    tag_b = self.ser.read(1)
                    if not tag_b:
                        # heartbeat: keep outer loop alive (coordinator drain/logging)
                        yield (ranges.copy(), width, height, False)
                        continue

                    tag = tag_b[0]

                    if tag == TAG_RANGE:
                        payload = self._read_exact(8)  # still exact; timeout applies per chunk read
                        start, end = struct.unpack("<II", payload)
                        ranges.append((start, end))
                        yield (ranges.copy(), width, height, False)
                        continue

                    if tag == TAG_END:
                        yield (ranges.copy(), width, height, True)
                        return

                    # Unknown tag: ignore or treat as error. Ignore is safer in bring-up.
                    # (If you prefer strict, raise RuntimeError here.)
                    continue
            finally:
                self.ser.timeout = old_timeout

        finally:
            self.mutex_lock.release()

    def glitch_scan(self, heartbeat_s: float = 0.25):
        """
        Starts scan and yields glitch range updates with heartbeat.
        """
        self.send_cmd("SCAN:GLITCH ON")
        yield from self.read_glitch_ranges_incremental(heartbeat_s=heartbeat_s)

    # ----------------- modulator (AD9833) -----------------

    def set_mod_freq(self, hz: int):
        hz = max(0, min(1_000_000, int(hz)))
        self.params["MOD_FREQ"] = hz
        self.send_cmd(f"MOD:FREQ {hz}")

    def set_mod_wave(self, wave: str):
        wave = wave.upper()
        if wave not in self.limits["MOD_WAVE"]:
            raise ValueError(f"Invalid waveform: {wave}")
        self.params["MOD_WAVE"] = wave
        self.send_cmd(f"MOD:WAVE {wave}")

    def set_mod_enabled(self, on: bool):
        v = 1 if on else 0
        self.params["MOD_EN"] = v
        self.send_cmd("MOD:ON" if on else "MOD:OFF")

    def set_scan_channels(self, mask: int):
        """Set ADC channel bitmask: 1=A0, 2=A1, 4=A2 (e.g. 5=A0+A2)."""
        mask = max(1, min(7, int(mask)))
        self.params["SCAN_CHANNELS"] = mask
        self.send_cmd(f"SCAN:CHAN {mask}")

    def set_line_settle(self, n: int):
        """Set number of dwell periods to wait (no sampling) at start of each scan line."""
        n = max(1, min(64, int(n)))
        self.send_cmd(f"LINE_SETTLE {n}")

    def set_xy(self, x: int, y: int):
        """Move galvo to absolute position."""
        x = max(0, min(65535, int(x)))
        y = max(0, min(65535, int(y)))
        self.send_cmd(f"XY {x} {y}")

    def read_power(self) -> int:
        """Read the transmit power sensor via POWER?. Returns raw 12-bit value.
        NOTE: the physical pin POWER? reads is set in firmware; see the POWER?
        handler. Transmit power is wired to A2 — firmware must read A2 for this
        to be correct (older firmware read A1 = lock-in)."""
        ret = self.send_cmd("POWER?", True)
        return int(ret.strip())

    def query_conf(self) -> str:
        """Query full device config."""
        return self.send_cmd("CONF?", True) or ""

    def laser_arm(self, arm: bool = True):
        """Arm/disarm the laser safety interlock."""
        self.send_cmd(f"LASER:MODE {'ARM' if arm else 'DISARM'}")

    def laser_pulse(self, us: int):
        """Fire a timed laser pulse."""
        self.send_cmd(f"LASER:MODE PULSE {int(us)}")
