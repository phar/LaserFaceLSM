/*
  Laser Current Driver — RP2040 (Pico) + MCP4728 DAC

  4-channel laser current source with ARM/ENAB safety gating,
  soft-start ramp, and kill FET interlock.

  NOTE: This firmware is SUPERSEDED by laser-thermal-nano for new builds.
  Kept for reference and for standalone Pico-based laser driver setups.

  Hardware:
    MCP4728 I2C DAC at 0x60 — 4-channel 12-bit current control
    KILL_PIN = GP15 — low-side kill FET (HIGH = allow current path)
    I2C: default Pico I2C pins

  Analog model:
    Vref = DAC_FS_V * VREF_SCALE (resistor divider)
    I_out = Vref / RSENSE
    RSENSE = 1.9 ohm, divider = 2.2k / (22k + 2.2k)
    I_MAX ~136 mA (soft limit in firmware)

  Baud: 115200

  SCPI command set (leading colon required):
    *IDN?  / :IDN?         -> "LASER-DRIVER,FW1.0,MCP=OK|MISS"

    Global:
      :ARM?                -> "0" or "1"
      :ARM 0|1             -> disarm/arm (clears enables on ARM 1, zeros on ARM 0)
      :CONF?               -> global config + per-channel settings
      :STAT?               -> per-channel live ramp state
      :SAVE                -> save config to MCP4728 EEPROM
      :LOAD                -> load from MCP4728 EEPROM (outputs stay off)
      :I2C:SCAN?           -> dump detected I2C addresses
      :MCP?                -> dump DAC/EEPROM raw codes

    Per-channel (n = 1..4):
      :CHANn:ENAB 0|1     -> enable/disable channel
      :CHANn:SET:MA <float> -> set target current (mA)
      :CHANn:RAMP <ms>    -> set ramp time (0-60000 ms)
*/
// RP2040 (Arduino Mbed core or Earle RP2040 core) + Adafruit_MCP4728
// 4-channel laser DAC driver with SCPI-ish interface and ARM/ENAB gating + kill FET on GP15.

#include <Arduino.h>
#include <Wire.h>
#include <Adafruit_MCP4728.h>
#include <ctype.h>
#include <string.h>
#include <stdlib.h>

// -------- Config --------
static const uint8_t  NUM_CH        = 4;
static const uint32_t I2C_HZ        = 400000;
static const uint8_t  MCP4728_ADDR  = 0x60;   // MCP4728 default
static const uint8_t  KILL_PIN      = 15;     // low-side kill FET gate

// -------- Analog model --------
static const float DAC_FS_V    = 3.3f;

static const float RSENSE_OHMS = 1.9f;       // effective Rsense
static const float R_DIV_TOP    = 22000.0f;
static const float R_DIV_BOTTOM =  2200.0f;
static const float VREF_SCALE   = (R_DIV_BOTTOM / (R_DIV_TOP + R_DIV_BOTTOM));
static const float I_MAX_MA     =    (VREF_SCALE * DAC_FS_V * 1000.0f) / RSENSE_OHMS;
static const uint16_t DAC_MAX_CODE = 4095;

// Soft-start ramp
static const uint16_t DEFAULT_RAMP_MS = 500;
static const uint16_t RAMP_MS_MAX     = 60000;

// Control loop
static const uint16_t CONTROL_HZ        = 100;
static const uint32_t CONTROL_PERIOD_MS = 1000 / CONTROL_HZ;

// -------- Types / State --------
struct ChanCfg {
  uint8_t  enabled;   // 0/1 (logical enable; only effective when armed)
  float    target_ma; // requested current
  uint16_t ramp_ms;   // time to ramp from 0 -> target
};

struct Settings {
  ChanCfg ch[NUM_CH];
};

struct ChanState {
  float ramp_ma; // current ramped value
};

static Settings  g_set;
static ChanState g_state[NUM_CH];
static uint8_t   g_armed   = 0;   // global ARM gate
static bool      g_mcp_ok  = false; // MCP4728 present/OK

static Adafruit_MCP4728 mcp;

// -------- Helpers --------
static inline float clampf(float x, float lo, float hi) {
  if (x < lo) return lo;
  if (x > hi) return hi;
  return x;
}

static inline MCP4728_channel_t idxToChan(uint8_t idx) {
  switch (idx) {
    case 0: return MCP4728_CHANNEL_A;
    case 1: return MCP4728_CHANNEL_B;
    case 2: return MCP4728_CHANNEL_C;
    default: return MCP4728_CHANNEL_D;
  }
}

// ma → DAC code, accounting for divider and Rsense
static inline uint16_t maToDac12(float ma) {
  if (ma < 0.0f)     ma = 0.0f;
  if (ma > I_MAX_MA) ma = I_MAX_MA;

  float code_f = ma * RSENSE_OHMS * (float)DAC_MAX_CODE
                 / (1000.0f * VREF_SCALE * DAC_FS_V);

  if (code_f < 0.0f)                code_f = 0.0f;
  if (code_f > (float)DAC_MAX_CODE) code_f = (float)DAC_MAX_CODE;
  return (uint16_t)(code_f + 0.5f);
}

// DAC code → ma
static inline float dac12ToMa(uint16_t code12) {
  code12 &= 0x0FFF;

  float ma = (float)code12 * VREF_SCALE * DAC_FS_V * 1000.0f
             / (RSENSE_OHMS * (float)DAC_MAX_CODE);

  if (ma < 0.0f)     ma = 0.0f;
  if (ma > I_MAX_MA) ma = I_MAX_MA;
  return ma;
}

static void settingsDefaults(Settings &s) {
  for (uint8_t i = 0; i < NUM_CH; i++) {
    s.ch[i].enabled   = 0;
    s.ch[i].target_ma = 0.0f;
    s.ch[i].ramp_ms   = DEFAULT_RAMP_MS;
  }
}

static void dacApplyChannel(uint8_t ch, float ma) {
  if (!g_mcp_ok) return;
  uint16_t code = maToDac12(ma);
  mcp.setChannelValue(idxToChan(ch), code);
}

static void dacAllZero() {
  if (!g_mcp_ok) return;
  mcp.fastWrite(0, 0, 0, 0);
}

// Global hard-off: disarm, clear enables/ramps, zero DACs, open kill FET
static void forceOutputsOff() {
  g_armed = 0;
  for (uint8_t i = 0; i < NUM_CH; i++) {
    g_set.ch[i].enabled   = 0;
    g_state[i].ramp_ma    = 0.0f;
  }
  dacAllZero();
  digitalWrite(KILL_PIN, LOW);   // kill FET off, branch open
}

// -------- EEPROM via Adafruit_MCP4728 --------
static bool loadFromMcpEeprom(Settings &s) {
  if (!g_mcp_ok) return false;
  for (uint8_t i = 0; i < NUM_CH; i++) {
    MCP4728_channel_t ch = idxToChan(i);
    uint16_t ev = mcp.getEEPROMValue(ch) & 0x0FFF;
    s.ch[i].enabled   = (ev != 0) ? 1 : 0;
    s.ch[i].target_ma = dac12ToMa(ev);
    s.ch[i].ramp_ms   = DEFAULT_RAMP_MS;
  }
  return true;
}

static bool saveToMcpEeprom(const Settings &s) {
  if (!g_mcp_ok) return false;
  for (uint8_t i = 0; i < NUM_CH; i++) {
    MCP4728_channel_t ch = idxToChan(i);
    uint16_t code = 0;
    if (s.ch[i].enabled && s.ch[i].target_ma > 0.0f) {
      code = maToDac12(s.ch[i].target_ma);
    }
    mcp.setChannelValue(ch, code);
  }
  return mcp.saveToEEPROM();
}

// -------- Control loop --------
static void controlTick(uint32_t dt_ms) {
  if (!g_mcp_ok) return;  // no MCP, nothing to drive

  for (uint8_t ch = 0; ch < NUM_CH; ch++) {
    if (!g_armed || !g_set.ch[ch].enabled) {
      g_state[ch].ramp_ma = 0.0f;
      dacApplyChannel(ch, 0.0f);
      continue;
    }

    float tgt = clampf(g_set.ch[ch].target_ma, 0.0f, I_MAX_MA);
    uint16_t ramp = g_set.ch[ch].ramp_ms ? g_set.ch[ch].ramp_ms : DEFAULT_RAMP_MS;

    float step = (ramp == 0)
                 ? tgt
                 : (tgt * ((float)dt_ms / (float)ramp));
    if (step < 0.001f) step = 0.001f;

    if (g_state[ch].ramp_ma < tgt) {
      g_state[ch].ramp_ma += step;
      if (g_state[ch].ramp_ma > tgt) g_state[ch].ramp_ma = tgt;
    } else if (g_state[ch].ramp_ma > tgt) {
      g_state[ch].ramp_ma -= step;
      if (g_state[ch].ramp_ma < tgt) g_state[ch].ramp_ma = tgt;
    }

    dacApplyChannel(ch, g_state[ch].ramp_ma);
  }
}

// -------- Reporting --------
static void printConf() {
  Serial.print("ARM=");        Serial.print((unsigned)g_armed);
  Serial.print(" MCP=");       Serial.print(g_mcp_ok ? "OK" : "MISS");
  Serial.print(" RSENSE=");    Serial.print(RSENSE_OHMS, 3);
  Serial.print(" VREFSCALE="); Serial.print(VREF_SCALE, 4);
  Serial.print(" IMAX=");      Serial.print(I_MAX_MA, 2);
  Serial.println();

  for (uint8_t i = 0; i < NUM_CH; i++) {
    Serial.print("CH"); Serial.print(i + 1);
    Serial.print(" EN=");     Serial.print((unsigned)g_set.ch[i].enabled);
    Serial.print(" TGT=");    Serial.print(g_set.ch[i].target_ma, 3); Serial.print("mA");
    Serial.print(" RAMPMS="); Serial.print((unsigned)g_set.ch[i].ramp_ms);
    Serial.println();
  }
}

static void printStat() {
  for (uint8_t i = 0; i < NUM_CH; i++) {
    Serial.print("CH"); Serial.print(i + 1);
    Serial.print(" EN=");   Serial.print((unsigned)g_set.ch[i].enabled);
    Serial.print(" RAMP="); Serial.print(g_state[i].ramp_ma, 3); Serial.print("mA");
    Serial.println();
  }
}

// I2C scan
static void i2cScan() {
  for (int addr = 1; addr < 127; addr++) {
    Wire.beginTransmission(addr);
    if (Wire.endTransmission() == 0) {
      Serial.print("0x");
      if (addr < 16) Serial.print("0");
      Serial.println(addr, HEX);
    }
  }
}

// Dump DAC + EEPROM raw codes from chip
static void dumpMcp() {
  if (!g_mcp_ok) {
    Serial.println("ERR:NO_MCP");
    return;
  }
  for (uint8_t i = 0; i < NUM_CH; i++) {
    MCP4728_channel_t ch = idxToChan(i);
    uint16_t dv = mcp.getChannelValue(ch) & 0x0FFF;
    uint16_t ev = mcp.getEEPROMValue(ch) & 0x0FFF;

    Serial.print("CH"); Serial.print(i + 1);
    Serial.print(" DAC=0x");
    if (dv < 0x100) Serial.print("0");
    if (dv < 0x10)  Serial.print("0");
    Serial.print(dv, HEX);

    Serial.print(" EEPROM=0x");
    if (ev < 0x100) Serial.print("0");
    if (ev < 0x10)  Serial.print("0");
    Serial.print(ev, HEX);

    Serial.println();
  }
}

// -------- SCPI parser --------
static void toUpperInPlace(char *s) {
  while (*s) {
    *s = (char)toupper((unsigned char)*s);
    s++;
  }
}

static int parseChanIndex(const char *s_upper) {
  const char *p = strstr(s_upper, "CHAN");
  if (!p) return -1;
  int n = atoi(p + 4);
  if (n < 1 || n > (int)NUM_CH) return -1;
  return n - 1;
}

static void handleLine(char *line) {
  size_t n = strlen(line);
  while (n && (line[n - 1] == '\n' || line[n - 1] == '\r')) line[--n] = 0;
  if (!n) return;

  char up[256];
  strncpy(up, line, sizeof(up) - 1);
  up[sizeof(up) - 1] = 0;
  toUpperInPlace(up);

  // IDN
  if (!strcmp(up, ":IDN?") || !strcmp(up, "*IDN?")) {
    Serial.print("LASER-DRIVER,FW1.0,MCP=");
    Serial.println(g_mcp_ok ? "OK" : "MISS");
    return;
  }

  // ARM?
  if (!strcmp(up, ":ARM?")) {
    Serial.println(g_armed ? "1" : "0");
    return;
  }

  // ARM <0|1>
  if (!strncmp(up, ":ARM", 4) && up[4] != '?') {
    char *sp = strrchr(line, ' ');
    int v = sp ? atoi(sp + 1) : 0;

    if (v != 0) {
      g_armed = 1;
      for (uint8_t i = 0; i < NUM_CH; i++) {
        g_set.ch[i].enabled = 0;      // must re-enable after ARM
        g_state[i].ramp_ma  = 0.0f;
      }
      dacAllZero();
      digitalWrite(KILL_PIN, HIGH);   // close kill FET: allow return path
    } else {
      forceOutputsOff();              // also opens kill FET
    }

    Serial.println("OK");
    return;
  }

  // CONF / STAT
  if (!strcmp(up, ":CONF?")) { printConf(); return; }
  if (!strcmp(up, ":STAT?")) { printStat(); return; }

  // I2C:SCAN?
  if (!strcmp(up, ":I2C:SCAN?")) {
    i2cScan();
    return;
  }

  // MCP?
  if (!strcmp(up, ":MCP?")) {
    dumpMcp();
    return;
  }

  // LOAD
  if (!strcmp(up, ":LOAD")) {
    Settings tmp;
    settingsDefaults(tmp);
    if (loadFromMcpEeprom(tmp)) {
      g_set = tmp;
    }
    forceOutputsOff();
    Serial.println(g_mcp_ok ? "OK" : "ERR:NO_MCP");
    return;
  }

  // SAVE
  if (!strcmp(up, ":SAVE")) {
    bool ok = saveToMcpEeprom(g_set);
    Serial.println(ok ? "OK" : "ERR:NO_MCP");
    return;
  }

  // Channel commands
  if (strstr(up, ":CHAN")) {
    int ch = parseChanIndex(up);
    if (ch < 0) { Serial.println("ERR"); return; }

    // :CHANn:ENAB v
    if (strstr(up, ":ENAB")) {
      char *sp = strrchr(line, ' ');
      int v = sp ? atoi(sp + 1) : 0;
      g_set.ch[ch].enabled = (v != 0) ? 1 : 0;
      g_state[ch].ramp_ma  = 0.0f;  // ramp from 0 when (re)enabled
      Serial.println("OK");
      return;
    }

    // :CHANn:SET:MA v
    if (strstr(up, ":SET:MA")) {
      char *sp = strrchr(line, ' ');
      if (!sp) { Serial.println("ERR"); return; }
      float val = (float)atof(sp + 1);
      g_set.ch[ch].target_ma = clampf(val, 0.0f, I_MAX_MA);
      Serial.println("OK");
      return;
    }

    // :CHANn:RAMP ms
    if (strstr(up, ":RAMP")) {
      char *sp = strrchr(line, ' ');
      if (!sp) { Serial.println("ERR"); return; }
      long ms = atol(sp + 1);
      if (ms < 0) ms = 0;
      if (ms > (long)RAMP_MS_MAX) ms = (long)RAMP_MS_MAX;
      g_set.ch[ch].ramp_ms = (uint16_t)ms;
      Serial.println("OK");
      return;
    }
  }

  Serial.println("ERR");
}

// -------- Serial line buffer --------
static char   g_line[256];
static size_t g_len = 0;

static void serialPoll() {
  while (Serial.available() > 0) {
    int c = Serial.read();
    if (c < 0) break;
    if (c == '\n' || c == '\r') {
      if (g_len) {
        g_line[g_len] = 0;
        handleLine(g_line);
        g_len = 0;
      }
    } else if (isprint((unsigned char)c)) {
      if (g_len < sizeof(g_line) - 1) {
        g_line[g_len++] = (char)c;
      }
    }
  }
}

// -------- Arduino entry --------
static uint32_t t_control_ms = 0;

void setup() {
  Serial.begin(115200);
  delay(200);
  Serial.println("BOOT");

  pinMode(KILL_PIN, OUTPUT);
  digitalWrite(KILL_PIN, LOW);  // kill FET off: branch open

  Wire.begin();         // default pins for this board
  Wire.setClock(I2C_HZ);

  g_mcp_ok = mcp.begin(MCP4728_ADDR);
  if (!g_mcp_ok) {
    Serial.println("ERR: MCP4728 not found, MCP=MISS");
  } else {
    Serial.println("MCP4728 OK");
  }

  settingsDefaults(g_set);
  for (uint8_t i = 0; i < NUM_CH; i++) g_state[i].ramp_ma = 0.0f;
  g_armed = 0;
  dacAllZero();

  // Load EEPROM profile into config but keep outputs OFF and kill FET open
  if (g_mcp_ok) {
    Settings tmp;
    settingsDefaults(tmp);
    if (loadFromMcpEeprom(tmp)) {
      g_set = tmp;
    }
  }
  forceOutputsOff();

  Serial.println("LASER-DRIVER,FW1.0 READY");
  t_control_ms = millis();
}

void loop() {
  serialPoll();

  uint32_t now = millis();
  if ((uint32_t)(now - t_control_ms) >= CONTROL_PERIOD_MS) {
    uint32_t dt = now - t_control_ms;
    t_control_ms = now;
    if (dt == 0) dt = 1;
    controlTick(dt);
  }
}