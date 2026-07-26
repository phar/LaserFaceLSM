#!/usr/bin/env python3
"""
MENU_LABEL = "Sikai Keyboard Programmer"

SIKAI Mini Keyboard HID Programmer

Reverse-engineered from MINI_KEYBOARD.exe (Qt/hidapi app).
Programs key mappings and LED colors on SIKAI/generic Chinese mini keyboards.

VID: 0x1189
PIDs: 0x8840, 0x8850, 0x8851, 0x8830-0x8833, 0x8842

Protocol (RE'd from widget.o disassembly):
  - 64-byte HID reports (+ 1 byte report ID = 65 bytes total)
  - Key write packet: [0x00, 0x03, 0xFE, layer, key_idx, modifier, 0x00, usage, ...]
  - LED packet: [0x00, 0xB0, layer, key_idx, color_idx, ...]
  - Save: triggered by writing all layers then a finalize packet
  - 3 layers, up to 60 keys per layer
  - 16 predefined RGB colors per layer

Requires: pip install hidapi
"""

import hid
import sys
import time

VID = 0x1189
KNOWN_PIDS = [0x8840, 0x8850, 0x8851, 0x8830, 0x8831, 0x8832, 0x8833, 0x8842]

# Standard USB HID keyboard usage codes
KEY_MAP = {
    'a': 0x04, 'b': 0x05, 'c': 0x06, 'd': 0x07, 'e': 0x08, 'f': 0x09,
    'g': 0x0A, 'h': 0x0B, 'i': 0x0C, 'j': 0x0D, 'k': 0x0E, 'l': 0x0F,
    'm': 0x10, 'n': 0x11, 'o': 0x12, 'p': 0x13, 'q': 0x14, 'r': 0x15,
    's': 0x16, 't': 0x17, 'u': 0x18, 'v': 0x19, 'w': 0x1A, 'x': 0x1B,
    'y': 0x1C, 'z': 0x1D,
    '1': 0x1E, '2': 0x1F, '3': 0x20, '4': 0x21, '5': 0x22, '6': 0x23,
    '7': 0x24, '8': 0x25, '9': 0x26, '0': 0x27,
    'enter': 0x28, 'esc': 0x29, 'backspace': 0x2A, 'tab': 0x2B,
    'space': 0x2C, '-': 0x2D, '=': 0x2E, '[': 0x2F, ']': 0x30,
    '\\': 0x31, ';': 0x33, "'": 0x34, '`': 0x35, ',': 0x36,
    '.': 0x37, '/': 0x38,
    'f1': 0x3A, 'f2': 0x3B, 'f3': 0x3C, 'f4': 0x3D, 'f5': 0x3E,
    'f6': 0x3F, 'f7': 0x40, 'f8': 0x41, 'f9': 0x42, 'f10': 0x43,
    'f11': 0x44, 'f12': 0x45,
    'up': 0x52, 'down': 0x51, 'left': 0x50, 'right': 0x4F,
}

# Consumer HID usage codes (16-bit)
CONSUMER_MAP = {
    'vol_up': 0x00E9, 'vol_down': 0x00EA, 'mute': 0x00E2,
    'play': 0x00CD, 'stop': 0x00B7, 'next': 0x00B5, 'prev': 0x00B6,
    'calc': 0x0192, 'browser': 0x0223, 'mail': 0x018A,
}

# Modifier bits
MOD_NONE  = 0x00
MOD_LCTRL = 0x01
MOD_LSHIFT= 0x02
MOD_LALT  = 0x04
MOD_LGUI  = 0x08
MOD_RCTRL = 0x10
MOD_RSHIFT= 0x20
MOD_RALT  = 0x40
MOD_RGUI  = 0x80

# 16 predefined LED colors (RGB, from firmware data table)
LED_COLORS = {
    0:  (0xFF, 0x00, 0x00, "Red"),
    1:  (0xFF, 0x80, 0x30, "Orange"),
    2:  (0xFF, 0xFF, 0x30, "Yellow"),
    3:  (0x00, 0xFF, 0x00, "Green"),
    4:  (0x00, 0xFF, 0xFF, "Cyan"),
    5:  (0x00, 0x00, 0xFF, "Blue"),
    6:  (0x80, 0x00, 0x80, "Purple"),
    7:  (0x8B, 0x00, 0x00, "DarkRed"),
    8:  (0xFF, 0xA5, 0x00, "OrangeRed"),
    9:  (0xFF, 0xFF, 0x96, "LightYellow"),
    10: (0x7D, 0xFF, 0x00, "Chartreuse"),
    11: (0x00, 0x8B, 0x8B, "DarkCyan"),
    12: (0x00, 0x00, 0x8B, "DarkBlue"),
    13: (0xFF, 0x00, 0xFF, "Magenta"),
    14: (0xFF, 0x66, 0x66, "Coral"),
    15: (0xFF, 0xC8, 0x64, "Gold"),
}


def find_device():
    """Find the SIKAI mini keyboard on USB."""
    for pid in KNOWN_PIDS:
        devs = hid.enumerate(VID, pid)
        if devs:
            return devs[0]
    
    # Try enumerating all HID devices and look for VID
    all_devs = hid.enumerate(VID, 0)
    if all_devs:
        print(f"Found device with unknown PID: 0x{all_devs[0]['product_id']:04x}")
        return all_devs[0]
    
    return None


def open_device():
    """Open the SIKAI mini keyboard."""
    dev_info = find_device()
    if not dev_info:
        print(f"No SIKAI keyboard found (VID=0x{VID:04x})")
        print("Available HID devices:")
        for d in hid.enumerate():
            if d['vendor_id']:
                print(f"  VID=0x{d['vendor_id']:04x} PID=0x{d['product_id']:04x} "
                      f"{d.get('product_string', '?')} [{d.get('manufacturer_string', '?')}]")
        return None
    
    print(f"Found: VID=0x{dev_info['vendor_id']:04x} PID=0x{dev_info['product_id']:04x} "
          f"path={dev_info['path']}")
    
    h = hid.device()
    h.open_path(dev_info['path'])
    h.set_nonblocking(1)
    return h


def read_config(dev):
    """Read current configuration from device."""
    # Send read command (based on RE of Read_configuration_clicked)
    # Report format TBD — need to sniff actual traffic
    buf = [0x00] * 65  # report ID 0 + 64 bytes
    buf[1] = 0xA1  # likely read command
    dev.write(buf)
    time.sleep(0.1)
    
    resp = dev.read(64, timeout_ms=1000)
    if resp:
        print(f"Response ({len(resp)} bytes): {bytes(resp).hex()}")
        return resp
    else:
        print("No response from device")
        return None


def write_key(dev, layer, key_index, hid_usage, modifier=MOD_NONE):
    """
    Write a key mapping to the device.
    
    Protocol (from HID_write disassembly at 0x23D0):
      Byte 0: 0x00 (HID report ID)
      Byte 1: 0x03 (write key command)
      Byte 2: 0xFE (magic / sub-command)
      Byte 3: layer (0-2)
      Byte 4: key_index
      Byte 5: key type (0x00=keyboard, 0x01=consumer)
      Byte 6: modifier byte
      Byte 7: 0x00 (reserved)
      Byte 8: HID usage code (low byte)
      Byte 9: HID usage code (high byte, for consumer keys)
    """
    is_consumer = isinstance(hid_usage, int) and hid_usage > 0xFF
    
    buf = [0x00] * 65
    buf[1] = 0x03       # write key command
    buf[2] = 0xFE       # magic byte
    buf[3] = layer & 0xFF
    buf[4] = key_index & 0xFF
    buf[5] = 0x01 if is_consumer else 0x00
    buf[6] = modifier & 0xFF
    buf[7] = 0x00
    buf[8] = hid_usage & 0xFF
    buf[9] = (hid_usage >> 8) & 0xFF if is_consumer else 0x00
    
    written = dev.write(buf)
    time.sleep(0.05)
    
    resp = dev.read(64, timeout_ms=500)
    status = "ok" if resp else "no response"
    if resp:
        status = f"resp={bytes(resp[:4]).hex()}"
    print(f"  [{status}] Layer {layer} Key {key_index} -> 0x{hid_usage:02x} mod=0x{modifier:02x}")
    return written


def set_led_color(dev, layer, key_index, color_index):
    """
    Set LED color for a key.
    
    Protocol (from SetRgb_Led_Key disassembly at 0x7F10):
      Byte 0: 0x00 (HID report ID)
      Byte 1: 0xB0 (LED command)
      Byte 2: layer (0-2)
      Byte 3: key_index
      Byte 4: color_index (0-15, maps to LED_COLORS table)
    """
    buf = [0x00] * 65
    buf[1] = 0xB0       # LED command
    buf[2] = layer & 0xFF
    buf[3] = key_index & 0xFF
    buf[4] = color_index & 0x0F
    
    dev.write(buf)
    time.sleep(0.05)
    
    resp = dev.read(64, timeout_ms=500)
    color = LED_COLORS.get(color_index, (0,0,0,"?"))
    print(f"  LED Layer {layer} Key {key_index} -> Color {color_index} ({color[3]})")


def save_to_device(dev):
    """
    Save/finalize configuration to device flash.
    
    The Windows software calls HID_write which sends all key data,
    then the device persists it. This sends a finalize command.
    """
    buf = [0x00] * 65
    buf[1] = 0x03
    buf[2] = 0xFF  # finalize marker (0xFF vs 0xFE for data)
    
    dev.write(buf)
    time.sleep(0.2)
    resp = dev.read(64, timeout_ms=1000)
    if resp:
        print(f"Save response: {bytes(resp[:8]).hex()}")
    else:
        print("Save sent (no response expected)")


def configure_for_microscope(dev):
    """
    Configure the SIKAI knob for microscope focus control.
    
    Target mapping (Layer 0):
      Knob CW   -> ] (0x30)
      Knob CCW  -> [ (0x2F)
      Button    -> \\ (0x31)
    
    LED colors:
      Knob CW   -> Green (scanning direction indicator)
      Knob CCW  -> Green
      Button    -> Cyan (mode toggle indicator)
    """
    print("=== Configuring for microscope focus control ===")
    print()
    
    print("Setting key mappings:")
    write_key(dev, 0, 0, KEY_MAP[']'])       # knob CW -> ]
    write_key(dev, 0, 1, KEY_MAP['['])       # knob CCW -> [
    write_key(dev, 0, 2, KEY_MAP['\\'])      # button -> backslash
    
    print()
    print("Setting LED colors:")
    set_led_color(dev, 0, 0, 3)   # Green for knob CW
    set_led_color(dev, 0, 1, 3)   # Green for knob CCW
    set_led_color(dev, 0, 2, 4)   # Cyan for button
    
    print()
    print("Saving to device...")
    save_to_device(dev)
    
    print()
    print("Configuration complete.")
    print("  Knob CW  = ] (focus up)")
    print("  Knob CCW = [ (focus down)")
    print("  Button   = \\ (coarse/fine toggle)")
    print()
    print("If keys are wrong, run 'sniff' to check key indices.")


def sniff_reports(dev, duration=10):
    """Listen for HID reports from the device for debugging."""
    print(f"Listening for HID reports for {duration}s... (press keys/turn knob)")
    start = time.time()
    while time.time() - start < duration:
        data = dev.read(64, timeout_ms=100)
        if data:
            elapsed = time.time() - start
            print(f"  [{elapsed:.1f}s] ({len(data)} bytes): {bytes(data).hex()}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "sniff":
        dev = open_device()
        if dev:
            sniff_reports(dev, duration=30)
            dev.close()
    elif len(sys.argv) > 1 and sys.argv[1] == "read":
        dev = open_device()
        if dev:
            read_config(dev)
            dev.close()
    elif len(sys.argv) > 1 and sys.argv[1] == "configure":
        dev = open_device()
        if dev:
            configure_for_microscope(dev)
            dev.close()
    elif len(sys.argv) > 1 and sys.argv[1] == "colors":
        print("Available LED colors:")
        for idx, (r, g, b, name) in sorted(LED_COLORS.items()):
            print(f"  {idx:2d}: #{r:02x}{g:02x}{b:02x} ({name})")
    elif len(sys.argv) > 1 and sys.argv[1] == "led" and len(sys.argv) == 5:
        dev = open_device()
        if dev:
            layer = int(sys.argv[2])
            key = int(sys.argv[3])
            color = int(sys.argv[4])
            set_led_color(dev, layer, key, color)
            save_to_device(dev)
            dev.close()
    elif len(sys.argv) > 1 and sys.argv[1] == "setkey" and len(sys.argv) >= 5:
        dev = open_device()
        if dev:
            layer = int(sys.argv[2])
            key = int(sys.argv[3])
            usage = sys.argv[4]
            mod = int(sys.argv[5], 0) if len(sys.argv) > 5 else 0
            if usage in KEY_MAP:
                write_key(dev, layer, key, KEY_MAP[usage], mod)
            elif usage in CONSUMER_MAP:
                write_key(dev, layer, key, CONSUMER_MAP[usage], mod)
            else:
                write_key(dev, layer, key, int(usage, 0), mod)
            save_to_device(dev)
            dev.close()
    else:
        print("SIKAI Mini Keyboard Programmer (RE'd protocol)")
        print(f"  VID=0x{VID:04x}, PIDs={[f'0x{p:04x}' for p in KNOWN_PIDS]}")
        print()
        print("Usage:")
        print("  sniff                          — listen for HID reports (30s)")
        print("  read                           — read current config")
        print("  configure                      — set microscope focus mappings")
        print("  colors                         — list available LED colors")
        print("  led <layer> <key> <color>       — set LED color (0-15)")
        print("  setkey <layer> <key> <usage> [mod] — set key mapping")
        print()
        print("Examples:")
        print("  sikai_programmer.py configure")
        print("  sikai_programmer.py setkey 0 0 ]")
        print("  sikai_programmer.py setkey 0 2 a 0x02  # Shift+A")
        print("  sikai_programmer.py led 0 0 3           # Green LED")
        print("  sikai_programmer.py sniff")
        
        dev_info = find_device()
        if dev_info:
            print(f"\nDevice found: VID=0x{dev_info['vendor_id']:04x} PID=0x{dev_info['product_id']:04x}")
        else:
            print("\nNo device found. Plug in the keyboard and try again.")
