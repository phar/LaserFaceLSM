#!/usr/bin/env python3
"""
Shared UVC camera control via the external `uvcc` CLI.

Why this exists: on macOS, OpenCV/AVFoundation cannot set UVC exposure, gain, or
auto-exposure -- the property writes silently no-op and readbacks come back 0.
The `uvcc` command-line tool talks to the camera over libuvc and can actually
set these. This module wraps `uvcc` and, crucially, reports cleanly when it is
NOT installed so the GUIs can pop up a warning instead of silently doing nothing.

This module is intentionally Qt-free so it can be unit-tested headlessly and
imported from any tool. The GUIs handle the popup.

uvcc: https://github.com/joelpurra/uvcc   (install: `npm install --global uvcc`)

Control names / auto-exposure values below follow joelpurra/uvcc defaults. If
your uvcc build uses different names, edit the constants -- everything else keys
off them. You can also point at a specific binary via the UVCC_PATH env var.
"""

import os
import shutil
import subprocess

# UVC CT_AE_MODE_CONTROL is a bitmask per the UVC spec:
#   1 = Manual, 2 = Auto, 4 = Shutter priority, 8 = Aperture priority
# Cameras vary in which "auto" flavours they accept, so we try a list and take
# the first that sticks.
CONTROL_AUTO_EXPOSURE = "auto-exposure-mode"
CONTROL_EXPOSURE = "absolute-exposure-time"
CONTROL_GAIN = "gain"
AE_MANUAL_VALUES = [1]
AE_AUTO_VALUES = [8, 2]  # aperture-priority, then plain auto

# Extra places npm/homebrew commonly drop the binary that may not be on a GUI
# app's PATH (launchd-started apps often have a minimal PATH).
_EXTRA_DIRS = [
    "/opt/homebrew/bin",
    "/usr/local/bin",
    os.path.expanduser("~/.npm-global/bin"),
    os.path.expanduser("~/node_modules/.bin"),
]

INSTALL_HINT = (
    "uvcc was not found.\n\n"
    "macOS/OpenCV cannot control UVC exposure, gain, or auto-exposure, so these "
    "controls rely on the external `uvcc` tool.\n\n"
    "Install it with:\n"
    "    npm install --global uvcc\n\n"
    "Then make sure it is on PATH, or set the UVCC_PATH environment variable to "
    "the full path of the uvcc binary.\n\n"
    "Project: https://github.com/joelpurra/uvcc"
)


class UvccNotFound(Exception):
    """Raised when the uvcc binary cannot be located."""


class UvccError(Exception):
    """Raised when uvcc runs but returns an error / times out."""


def find_uvcc(explicit=None):
    """Locate the uvcc binary. Returns an absolute path or None.

    Search order: explicit arg -> UVCC_PATH env -> PATH -> common install dirs.
    """
    if explicit and os.path.exists(explicit):
        return explicit
    env = os.environ.get("UVCC_PATH")
    if env and os.path.exists(env):
        return env
    found = shutil.which("uvcc")
    if found:
        return found
    for d in _EXTRA_DIRS:
        candidate = os.path.join(d, "uvcc")
        if os.path.exists(candidate):
            return candidate
    return None


def available(explicit=None):
    """True if a uvcc binary can be located."""
    return find_uvcc(explicit) is not None


def _run(args, explicit=None, timeout=6):
    exe = find_uvcc(explicit)
    if exe is None:
        raise UvccNotFound("uvcc binary not found")
    try:
        result = subprocess.run(
            [exe] + [str(a) for a in args],
            capture_output=True, text=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        raise UvccError(f"uvcc timed out after {timeout}s") from exc
    except OSError as exc:
        raise UvccError(f"failed to execute uvcc: {exc}") from exc
    return result.returncode, (result.stdout or "").strip(), (result.stderr or "").strip()


def get_control(name, explicit=None):
    """Read a control value (string). Raises UvccNotFound / UvccError."""
    rc, out, err = _run(["get", name], explicit)
    if rc != 0:
        raise UvccError(err or out or f"uvcc get {name} failed (rc={rc})")
    return out


def set_control(name, value, explicit=None):
    """Set a control value. Raises UvccNotFound / UvccError."""
    rc, out, err = _run(["set", name, str(value)], explicit)
    if rc != 0:
        raise UvccError(err or out or f"uvcc set {name} {value} failed (rc={rc})")
    return out


def set_auto_exposure(enabled, explicit=None):
    """Enable/disable auto-exposure. Returns the accepted mode value.

    Tries each candidate value until one is accepted; raises the last error if
    none work (so the caller can surface it).
    """
    values = AE_AUTO_VALUES if enabled else AE_MANUAL_VALUES
    last_err = None
    for v in values:
        try:
            set_control(CONTROL_AUTO_EXPOSURE, v, explicit)
            return v
        except UvccError as exc:
            last_err = exc
    raise last_err or UvccError("no auto-exposure-mode value was accepted")


def set_exposure(value, explicit=None):
    """Set absolute exposure time (uvcc units). Auto-exposure must be off/manual."""
    return set_control(CONTROL_EXPOSURE, int(round(float(value))), explicit)


def set_gain(value, explicit=None):
    return set_control(CONTROL_GAIN, int(round(float(value))), explicit)


if __name__ == "__main__":
    # Tiny CLI probe: `python uvc_control.py`
    path = find_uvcc()
    if path:
        print(f"uvcc found: {path}")
    else:
        print("uvcc NOT found.\n")
        print(INSTALL_HINT)
