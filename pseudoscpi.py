import threading
import serial
import time
import json
import contextlib

from serial.tools import list_ports

BAUDRATE = 2_000_000
# VIDs we care about
VID_RP2040   = 0x2E8A
VID_ARDUINO1 = 0x2341
VID_ARDUINO2 = 0x2A03
VID_CH340    = 0x1A86
VID_FTDI     = 0x0403

class PseudoSCPIDevice():
    # Subclasses should override this with the exact *IDN? reply they expect.
    # Example:
    #   device_ident = "STONEDCODER,LASER-DRIVER,MCP4728,FW1.0"
    device_ident: str = ""
    ALLOWED_VIDS = {VID_RP2040, VID_ARDUINO1, VID_ARDUINO2, VID_CH340, VID_FTDI}


    def __init__(self, port, baud=BAUDRATE, timeout=1.0):
        self.ser = None
        self.port = port
        self.timeout = timeout
        self.isconnected = False
        self.baud = baud
        self.debug = False
        self.reset_default_params()
        self.mutex_lock = threading.Lock()
        self.load_config(self.config_file)

    # ----------------- config / params -----------------

    def load_config(self, config_file):
        try:
            f = open(config_file)
            config = json.load(f)
            for i, v in config.items():
                if i in self.params:
                    self.params[i] = v
        except FileNotFoundError:
            f = open(config_file, "w")
            json.dump(self.default_params, f)
            f.close()

    def reset_default_params(self):
        self.params = self.default_params.copy()

    def save_config(self):
        with open(self.config_file, "w") as f:
            json.dump(self.params, f, indent=2)

    # ----------------- connection -----------------

    def is_connected(self):
        return self.isconnected

    def connect(self, port=None):
        if port is not None:
            self.port = port

        self.ser = serial.Serial(self.port, baudrate=self.baud, timeout=self.timeout)
        self.isconnected = True
        time.sleep(2.0)  # wait for Arduino bootloader + sketch start
        self.ser.reset_input_buffer()  # flush boot messages and stale probe responses
        self.ser.reset_output_buffer()
        self._last_sent = {}  # clear cache so set_parameters() re-sends everything

        # Verify IDN matches exactly what this driver expects
        self.ident = self.send_cmd("*IDN?", True) or ""
        idn = self.ident.strip()

        if self.device_ident:
            if self.device_ident not in idn:
                raise RuntimeError(f"incorrect device ident (got {idn!r})")
            
            

    def close(self):
        self.disconnect()

    def disconnect(self):
        if self.ser is not None:
            try:
                self.ser.close()
            except Exception:
                pass
            self.ser = None
        self.isconnected = False

    def reconnect(self, port=None):
        self.disconnect()
        self.connect(port)

    # ----------------- SCPI send/receive -----------------

    def send_cmd(self, cmd: str, expect_reply: bool = False):
        # If not connected, do nothing and return
        if self.ser is None or not self.isconnected:
            if self.debug:
                print(f"send_cmd called while not connected: {cmd!r}")
            return None

        with self.mutex_lock:
            try:
                self.ser.reset_input_buffer()
                wire = (cmd.strip() + "\n").encode("ascii")
                self.ser.write(wire)
                if self.debug:
                    print(wire)

                self.ser.flush()  # TX only

                if not expect_reply:
                    return None

                return self._read_non_ok_line()

            except serial.serialutil.SerialException:
                self.disconnect()
                return None

    def _read_non_ok_line(self, timeout_s: float = 1.0) -> str:
        # assumes ser.timeout is set; this enforces an overall deadline
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            line = self.ser.readline()
            if not line:
                continue
            s = line.decode("ascii", errors="ignore").strip()
            if self.debug:
                print(s)
            if s and s != "OK":
                return s
        raise TimeoutError("Timed out waiting for reply")

    def _drain_ok(self, max_lines: int = 8):
        # use when expect_reply=False but device still emits OK
        for _ in range(max_lines):
            line = self.ser.readline()
            if not line:
                break
            s = line.decode("ascii", errors="ignore").strip()
            if self.debug:
                print(s)
            # keep draining; stop early if we see a non-OK (pushback not supported)
            if s and s != "OK":
                break

    # ----------------- port discovery -----------------
    def ports(self, probe_timeout: float = 0.1):
        """
        Return the first serial port that responds to *IDN? with this device's IDN.

        - Uses self.baud only (no multi-baud sweep).
        - Short read timeout; won't hang.
        - Filters to MCU-ish USB VIDs (RP2040, Arduino, CH340).
        - Adds a boot delay for Arduino boards so the sketch has time to start.
        - Skips initial 'OK' lines, mirroring _read_non_ok_line().
        - Early exit: returns as soon as one matching port is found.
        """
        dev_ident = (self.device_ident or "").strip()
        ports = list_ports.comports()
        if not ports:
            return []

        # If no device_ident configured, preserve old behavior.
        if not dev_ident:
            return ports


        def probe_idn_once(dev_path: str, baud: int, boot_delay: float) -> str | None:
            try:
                with contextlib.closing(
                    serial.Serial(
                        dev_path,
                        baudrate=baud,
                        timeout=probe_timeout,
                        write_timeout=probe_timeout,
                    )
                ) as ser:
                    # Give Arduino bootloader time to jump to sketch
                    if boot_delay > 0:
                        time.sleep(boot_delay)

                    ser.reset_input_buffer()
                    ser.reset_output_buffer()

                    # Send *IDN? twice — first may hit during sketch startup
                    for _ in range(2):
                        ser.write(b"*IDN?\n")
                        ser.flush()
                        time.sleep(0.1)

                    deadline = time.time() + probe_timeout
                    while time.time() < deadline:
                        line = ser.readline()
                        if not line:
                            continue
                        s = line.decode("ascii", errors="replace").strip()
                        if not s or s == "OK" or s == "ERR":
                            continue
                        return s

                    # One more shot with :IDN?
                    ser.reset_input_buffer()
                    ser.write(b":IDN?\n")
                    ser.flush()

                    deadline = time.time() + probe_timeout
                    while time.time() < deadline:
                        line = ser.readline()
                        if not line:
                            continue
                        s = line.decode("ascii", errors="replace").strip()
                        if not s or s == "OK" or s == "ERR":
                            continue
                        return s

            except Exception:
                return None

            return None

        for info in ports:
            dev_path = info.device

            # Skip stuff that's clearly not one of your boards
            if info.vid is not None and info.vid not in self.ALLOWED_VIDS:
                continue

            # Arduino bootloader delay; others basically zero
            if info.vid in (VID_ARDUINO1, VID_ARDUINO2, VID_CH340):
                boot_delay = 1.5  # seconds; Nano resets on DTR (both genuine and CH340 clones)
            else:
                boot_delay = 0.0

            idn = probe_idn_once(dev_path, self.baud, boot_delay)
            print(f"[ports] {dev_path} vid={hex(info.vid) if info.vid else None} idn={idn!r} match={dev_ident in (idn or '')}")
            if not idn:
                continue

            # More forgiving here; connect() still checks exact equality.
            if dev_ident in idn:
                info.idn = idn  # store full IDN for display in dropdown
                return [info]  # early exit on first match

        return []
