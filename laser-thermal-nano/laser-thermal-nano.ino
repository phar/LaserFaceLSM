/*
  Combined Laser Driver + Thermal Controller — Arduino Nano
  
  Merges:
    - 4-channel MCP4728 DAC laser current source (from laser_laser_microscope)
    - 2-channel Peltier thermal controller (from temp-ctrlr-test)
  
  Hardware:
    MCP4728 DAC on I2C (A4=SDA, A5=SCL) — laser current control
    KILL_PIN = D2 — laser kill FET (active HIGH = allow current)
    CH1_PELTIER_PIN = D5 — thermal CH1 Peltier cooling
    CH2_PELTIER_PIN = D3 — thermal CH2 Peltier cooling  
    CH1_HEATER_PIN = D10 — thermal CH1 heater (disabled for laser use)
    LED1_PIN = D6 — thermal CH1 stable indicator
    LED2_PIN = D9 — thermal CH2 indicator
    TH1_PIN = A0 — thermistor 1
    TH2_PIN = A1 — thermistor 2TH
    FB_PIN  = A2,A3,A6,A7 — laser current feedback (V across Rsense)

  SCPI command set (unified, no leading colon):
  
    *IDN?                          -> identification
    STATUS?                        -> full status dump
    SAVE                           -> save all config to EEPROM
    LOAD                           -> load config from EEPROM
    RESETCFG                       -> factory defaults

    Laser commands:
      LASER:ARM?                   -> 0 or 1
      LASER:ARM 0|1                -> arm/disarm laser
      LASER:CONF?                  -> laser config dump
      LASER:STAT?                  -> laser ramp status
      LASER:CH<n>:EN 0|1           -> enable/disable channel (n=1..4)
      LASER:CH<n>:EN?              -> query enable
      LASER:CH<n>:MA <float>       -> set target current
      LASER:CH<n>:MA?              -> query target current
      LASER:CH<n>:RAMP <ms>        -> set ramp time
      LASER:CH<n>:RAMP?            -> query ramp time
      LASER:CH<n>:RAMP:MA?         -> query current ramp value
      LASER:CH<n>:FB?              -> read measured current (mA) from feedback ADC
      LASER:CH<n>:FB:RAW?          -> read raw feedback ADC value
      LASER:CH<n>:FAULT?           -> 1 if the channel was auto-disabled by the
                                      open-diode detector; cleared by EN 1, ARM 1,
                                      FAULT:CLEAR, or RESETCFG
      LASER:CH<n>:FAULT:CLEAR      -> manually clear fault latch
      LASER:MCP?                   -> dump DAC/EEPROM codes
      LASER:I2C:SCAN?              -> I2C bus scan

    Thermal commands:
      THERM:CH<n>:T?               -> read temperature (n=1..2)
      THERM:CH<n>:RAW?             -> read raw ADC
      THERM:CH<n>:TSET <float>     -> set setpoint
      THERM:CH<n>:TSET?            -> query setpoint
      THERM:CH<n>:TOL <float>      -> set tolerance (CH1 only)
      THERM:CH<n>:TOL?             -> query tolerance
      THERM:CH<n>:KP <float>       -> set Kp (sets both heat and cool)
      THERM:CH<n>:KP?              -> query Kp
      THERM:CH<n>:KI <float>       -> set Ki (sets both heat and cool)
      THERM:CH<n>:KI?              -> query Ki
      THERM:CH<n>:KPH <float>      -> set Kp heat only
      THERM:CH<n>:KPH?             -> query Kp heat
      THERM:CH<n>:KIH <float>      -> set Ki heat only
      THERM:CH<n>:KIH?             -> query Ki heat
      THERM:CH<n>:KPC <float>      -> set Kp cool only
      THERM:CH<n>:KPC?             -> query Kp cool
      THERM:CH<n>:KIC <float>      -> set Ki cool only
      THERM:CH<n>:KIC?             -> query Ki cool
      THERM:CH<n>:ON               -> enable
      THERM:CH<n>:OFF              -> disable
      THERM:CH<n>:EN?              -> query enable
      THERM:CH<n>:LED?             -> query LED state
*/

#include <Arduino.h>
#include <Wire.h>
#include <EEPROM.h>
#include <math.h>

// ===================== PIN ASSIGNMENTS =====================
// Laser
static const uint8_t KILL_PIN = 2;
// Thermal
static const uint8_t CH1_PELTIER_PIN = 5;
static const uint8_t CH2_PELTIER_PIN = 3;
static const uint8_t CH1_HEATER_PIN  = 10;
static const uint8_t LED1_PIN        = 6;
static const uint8_t LED2_PIN        = 9;
static const uint8_t TH1_PIN         = A0;
static const uint8_t TH2_PIN         = A1;

// Laser current feedback — voltage across measurement resistor
// Each laser channel has a sense resistor; ADC reads V_sense = I * R_sense
// Uses internal 1.1V reference for better resolution on small sense voltages
// At 20mA × 1.9Ω = 38mV → ~35 counts (vs ~8 counts with 5V ref)
static const uint8_t FB_PIN[4]       = { A6, A7, A2, A3 };  // feedback ADC per laser ch
static const float   FB_VREF         = 1.1f;                 // ATmega328P internal reference
static const float   FB_RSENSE       = 1.9f;                 // sense resistor (ohms)

// ===================== LASER CONSTANTS =====================
static const uint8_t  LASER_NUM_CH    = 4;
static const uint32_t I2C_HZ          = 400000;
static const uint8_t  MCP4728_ADDR    = 0x60;
static const float    DAC_FS_V        = 3.3f;
static const float    RSENSE_OHMS     = 1.9f;
static const float    R_DIV_TOP       = 22000.0f;
static const float    R_DIV_BOTTOM    = 2200.0f;
static const float    VREF_SCALE      = (R_DIV_BOTTOM / (R_DIV_TOP + R_DIV_BOTTOM));
static const float    I_MAX_MA        = (VREF_SCALE * DAC_FS_V * 1000.0f) / RSENSE_OHMS;
static const uint16_t DAC_MAX_CODE    = 4095;
static const uint16_t DEFAULT_RAMP_MS = 500;
static const uint16_t RAMP_MS_MAX     = 60000;
static const uint16_t LASER_CTRL_HZ   = 100;
static const uint32_t LASER_CTRL_MS   = 1000 / LASER_CTRL_HZ;

// ===================== THERMAL CONSTANTS =====================
static const float    SERIES_RESISTOR  = 150000.0f;
static const float    THERM_NOMINAL    = 100000.0f;
static const float    THERM_NOMINAL_C  = 25.0f;
static const float    THERM_BETA       = 3950.0f;
static const uint32_t THERM_CTRL_MS    = 250;
static const uint32_t STARTUP_HOLD_MS  = 3000;
static const uint32_t PWM_WINDOW_MS    = 250;
static const uint32_t READY_HOLD_MS    = 2000;
static const uint8_t  ADC_SAMPLES      = 17;
static const uint16_t ADC_QUIET_US     = 2500;
static const float    COOL_INTEG_MAX   = 20.0f;
static const float    COOL_DECAY       = 0.80f;
static const float    READY_HYST_C     = 0.20f;

// ===================== OPEN-DIODE (LASER FAULT) DETECTION =====================
// Safety: if a channel is armed+enabled and has had time to reach its
// commanded current, but the feedback ADC reads ~0 mA, the laser diode is
// disconnected or blown. Auto-disable the channel so the user must
// explicitly re-enable it — which ramps from 0 instead of hitting the
// reconnected diode with full commanded current.
static const uint32_t OPEN_DETECT_MS        = 200;    // tick rate (one channel per tick)
static const uint32_t OPEN_FAULT_MS         = 300;    // must look "open" this long before tripping
static const uint32_t OPEN_SETTLE_MS        = 200;    // grace period after ramp reaches target
static const float    OPEN_THRESHOLD_FRAC   = 0.30f;  // measured < 30% of target → open
static const float    OPEN_THRESHOLD_MIN_MA = 2.0f;   // absolute floor (≈1 ADC LSB at 1.1V ref)
static const float    OPEN_MIN_TARGET_MA    = 3.0f;   // don't monitor targets below this (noise floor)

// ===================== MCP4728 MINIMAL DRIVER =====================
// Inline I2C driver to avoid Adafruit lib (saves RAM on Nano)
static bool g_mcp_ok = false;

static bool mcp_init() {
  Wire.beginTransmission(MCP4728_ADDR);
  return (Wire.endTransmission() == 0);
}

static void mcp_set_channel(uint8_t ch, uint16_t code) {
  code &= 0x0FFF;
  Wire.beginTransmission(MCP4728_ADDR);
  // Multi-write cmd: 0x40 | (ch << 1) | UDAC
  // UDAC=1 (bit 0) updates output immediately; without it only input register changes
  Wire.write(0x40 | (ch << 1) | 0x01);
  Wire.write((code >> 8) & 0x0F);
  Wire.write(code & 0xFF);
  Wire.endTransmission();
}

static void mcp_fast_write(uint16_t a, uint16_t b, uint16_t c, uint16_t d) {
  // Fast write: 2 bytes per channel, no command byte, no channel select
  // Format per channel: [0][0][PD1][PD0][D11:D8] [D7:D0]
  // PD=00 for normal operation
  Wire.beginTransmission(MCP4728_ADDR);
  Wire.write((a >> 8) & 0x0F); Wire.write(a & 0xFF);
  Wire.write((b >> 8) & 0x0F); Wire.write(b & 0xFF);
  Wire.write((c >> 8) & 0x0F); Wire.write(c & 0xFF);
  Wire.write((d >> 8) & 0x0F); Wire.write(d & 0xFF);
  Wire.endTransmission();
}

static uint16_t maToDac(float ma) {
  if (ma < 0.0f) ma = 0.0f;
  if (ma > I_MAX_MA) ma = I_MAX_MA;
  float code_f = ma * RSENSE_OHMS * (float)DAC_MAX_CODE / (1000.0f * VREF_SCALE * DAC_FS_V);
  if (code_f > (float)DAC_MAX_CODE) code_f = (float)DAC_MAX_CODE;
  if (code_f < 0.0f) code_f = 0.0f;
  return (uint16_t)(code_f + 0.5f);
}


// ===================== EEPROM CONFIG =====================
static const uint32_t EEPROM_MAGIC = 0x4C54334EUL; // "LT3N" (bumped: added heat gains)

struct LaserChanCfg {
  uint8_t  enabled;
  float    target_ma;
  uint16_t ramp_ms;
};

struct ThermChanCfg {
  float    setpointC;
  float    toleranceC;
  float    kpHeat;
  float    kiHeat;
  float    kpCool;
  float    kiCool;
  uint8_t  enabled;
};

struct Config {
  uint32_t     magic;
  uint8_t      laser_armed;
  LaserChanCfg laser[LASER_NUM_CH];
  ThermChanCfg therm[2];
  uint8_t      reserved[4];
};

static Config cfg;

// ===================== RUNTIME STATE =====================
struct LaserState { float ramp_ma; };
struct ThermState {
  float rawAdcF, tempC, error;
  float heatIntegral, coolIntegral;
  float heatOut, coolOut;
  bool  ledOn;
};

static LaserState lrt[LASER_NUM_CH];
static ThermState trt[2];
static uint32_t startupMs;

// Open-diode detection state (per channel)
static uint32_t g_open_pending_since[LASER_NUM_CH] = {0, 0, 0, 0};  // millis() of first "looks open" reading
static uint32_t g_at_target_since[LASER_NUM_CH]    = {0, 0, 0, 0};  // millis() since ramp first reached target
static uint8_t  g_fault_latched[LASER_NUM_CH]      = {0, 0, 0, 0};  // set when a channel was auto-disabled

// ===================== DEFAULTS =====================
static void setDefaults() {
  cfg.magic = EEPROM_MAGIC;
  cfg.laser_armed = 0;
  for (uint8_t i = 0; i < LASER_NUM_CH; i++) {
    cfg.laser[i].enabled   = 0;
    cfg.laser[i].target_ma = 0.0f;
    cfg.laser[i].ramp_ms   = DEFAULT_RAMP_MS;
  }
  cfg.therm[0].setpointC  = 15.0f;
  cfg.therm[0].toleranceC = 0.7f;
  cfg.therm[0].kpHeat     = 0.0f;
  cfg.therm[0].kiHeat     = 0.0f;
  cfg.therm[0].kpCool     = 0.12f;
  cfg.therm[0].kiCool     = 0.0010f;
  cfg.therm[0].enabled    = 1;
  cfg.therm[1].setpointC  = -17.0f;
  cfg.therm[1].toleranceC = 1.0f;
  cfg.therm[1].kpHeat     = 0.0f;
  cfg.therm[1].kiHeat     = 0.0f;
  cfg.therm[1].kpCool     = 0.0f;
  cfg.therm[1].kiCool     = 0.0f;
  cfg.therm[1].enabled    = 1;
}

static void saveConfig()  { EEPROM.put(0, cfg); }
static void loadConfig()  { EEPROM.get(0, cfg); if (cfg.magic != EEPROM_MAGIC) { setDefaults(); saveConfig(); } }

static void resetRuntime() {
  for (uint8_t i = 0; i < LASER_NUM_CH; i++) lrt[i].ramp_ma = 0.0f;
  for (uint8_t i = 0; i < 2; i++) {
    trt[i] = {0, NAN, 0, 0, 0, 0, 0, false};
  }
  for (uint8_t i = 0; i < LASER_NUM_CH; i++) {
    g_open_pending_since[i] = 0;
    g_at_target_since[i]    = 0;
    g_fault_latched[i]      = 0;
  }
  mcp_fast_write(0, 0, 0, 0);
  digitalWrite(KILL_PIN, LOW);
  digitalWrite(CH1_PELTIER_PIN, LOW);
  digitalWrite(CH1_HEATER_PIN, LOW);
  digitalWrite(CH2_PELTIER_PIN, LOW);
  digitalWrite(LED1_PIN, LOW);
  digitalWrite(LED2_PIN, LOW);
}

// ===================== THERMISTOR =====================
static float thermC(float adc) {
  if (adc <= 0.0f || adc >= 1023.0f) return NAN;
  float r = SERIES_RESISTOR * ((1023.0f - adc) / adc);
  float s = log(r / THERM_NOMINAL) / THERM_BETA + 1.0f / (THERM_NOMINAL_C + 273.15f);
  return 1.0f / s - 273.15f;
}

static float sampleAdc(uint8_t pin) {
  // Quiet sampling: turn off PWM outputs, sample, restore
  bool c1 = digitalRead(CH1_PELTIER_PIN);
  bool c2 = digitalRead(CH2_PELTIER_PIN);
  bool h1 = digitalRead(CH1_HEATER_PIN);
  digitalWrite(CH1_PELTIER_PIN, LOW);
  digitalWrite(CH2_PELTIER_PIN, LOW);
  digitalWrite(CH1_HEATER_PIN, LOW);
  delayMicroseconds(ADC_QUIET_US);

  int samples[ADC_SAMPLES];
  analogRead(pin); // throwaway
  for (uint8_t i = 0; i < ADC_SAMPLES; i++) {
    samples[i] = analogRead(pin);
    delayMicroseconds(120);
  }
  digitalWrite(CH1_PELTIER_PIN, c1);
  digitalWrite(CH2_PELTIER_PIN, c2);
  digitalWrite(CH1_HEATER_PIN, h1);

  // Sort and trim mean (drop 4 lowest, 4 highest, avg middle 9)
  for (uint8_t i = 0; i < ADC_SAMPLES - 1; i++)
    for (uint8_t j = i + 1; j < ADC_SAMPLES; j++)
      if (samples[j] < samples[i]) { int t = samples[i]; samples[i] = samples[j]; samples[j] = t; }
  long sum = 0;
  for (uint8_t i = 4; i <= 12; i++) sum += samples[i];
  return (float)sum / 9.0f;
}

// ===================== LASER CONTROL =====================
static void laserTick(uint32_t dt_ms) {
  if (!g_mcp_ok) return;
  for (uint8_t ch = 0; ch < LASER_NUM_CH; ch++) {
    if (!cfg.laser_armed || !cfg.laser[ch].enabled) {
      lrt[ch].ramp_ma = 0.0f;
      mcp_set_channel(ch, 0);
      continue;
    }
    float tgt = cfg.laser[ch].target_ma;
    if (tgt > I_MAX_MA) tgt = I_MAX_MA;
    uint16_t ramp = cfg.laser[ch].ramp_ms ? cfg.laser[ch].ramp_ms : DEFAULT_RAMP_MS;
    // Use max of current and target for step size so ramp-down isn't glacial
    float basis = (lrt[ch].ramp_ma > tgt) ? lrt[ch].ramp_ma : tgt;
    if (basis < 1.0f) basis = 1.0f;  // minimum 1mA basis for very low currents
    float step = basis * ((float)dt_ms / (float)ramp);
    if (step < 0.01f) step = 0.01f;
    if (lrt[ch].ramp_ma < tgt) { lrt[ch].ramp_ma += step; if (lrt[ch].ramp_ma > tgt) lrt[ch].ramp_ma = tgt; }
    else if (lrt[ch].ramp_ma > tgt) { lrt[ch].ramp_ma -= step; if (lrt[ch].ramp_ma < tgt) lrt[ch].ramp_ma = tgt; }
    mcp_set_channel(ch, maToDac(lrt[ch].ramp_ma));
  }
}

static void laserForceOff() {
  cfg.laser_armed = 0;
  for (uint8_t i = 0; i < LASER_NUM_CH; i++) { cfg.laser[i].enabled = 0; lrt[i].ramp_ma = 0.0f; }
  mcp_fast_write(0, 0, 0, 0);
  digitalWrite(KILL_PIN, LOW);
}

// Shared helper: sample FB ADC (current through sense resistor) for one
// channel, handling the analog-reference dance. Used by both the FB? SCPI
// handler and the open-diode detector.
static float sampleLaserFbMa(uint8_t idx) {
  analogReference(INTERNAL);
  analogRead(FB_PIN[idx]);           // throwaway after ref switch
  delayMicroseconds(ADC_QUIET_US);
  float adc = sampleAdc(FB_PIN[idx]);
  analogReference(DEFAULT);
  analogRead(TH1_PIN);               // resettle for thermistor reads
  float v = adc * FB_VREF / 1023.0f;
  return v / FB_RSENSE * 1000.0f;
}

// Open-diode detector — round-robins one channel per tick (every OPEN_DETECT_MS).
// Call at OPEN_DETECT_MS rate from loop(). Each channel ends up getting checked
// roughly every (OPEN_DETECT_MS * LASER_NUM_CH) ms.
static void openDetectTick() {
  static uint8_t ch = 0;
  uint8_t idx = ch;
  ch = (ch + 1) % LASER_NUM_CH;

  uint32_t now = millis();

  // Only monitor if we're actually driving current and have finished startup.
  if (!g_mcp_ok ||
      !cfg.laser_armed ||
      !cfg.laser[idx].enabled ||
      (now - startupMs) < STARTUP_HOLD_MS) {
    g_open_pending_since[idx] = 0;
    g_at_target_since[idx]    = 0;
    return;
  }

  float target = cfg.laser[idx].target_ma;
  if (target < OPEN_MIN_TARGET_MA) {
    // Target too small to distinguish from ADC noise — can't meaningfully detect open.
    g_open_pending_since[idx] = 0;
    g_at_target_since[idx]    = 0;
    return;
  }

  // Require ramp to have reached (or re-reached) the target before we sample.
  // Handles both ramp-up from 0 and ramp-down to a new lower target.
  float settle_ma = target * 0.10f;
  if (settle_ma < 1.0f) settle_ma = 1.0f;
  float diff = fabs(lrt[idx].ramp_ma - target);
  if (diff > settle_ma) {
    g_at_target_since[idx]    = 0;
    g_open_pending_since[idx] = 0;
    return;
  }
  if (g_at_target_since[idx] == 0) g_at_target_since[idx] = now;
  if ((now - g_at_target_since[idx]) < OPEN_SETTLE_MS) {
    g_open_pending_since[idx] = 0;
    return;
  }

  // Sample feedback. ~4-5ms, includes quiet-PWM ADC dance.
  float measured = sampleLaserFbMa(idx);

  // Threshold: 30% of target, but never less than OPEN_THRESHOLD_MIN_MA.
  float thr = target * OPEN_THRESHOLD_FRAC;
  if (thr < OPEN_THRESHOLD_MIN_MA) thr = OPEN_THRESHOLD_MIN_MA;

  if (measured < thr) {
    if (g_open_pending_since[idx] == 0) g_open_pending_since[idx] = now;
    if ((now - g_open_pending_since[idx]) >= OPEN_FAULT_MS) {
      // TRIP. Disable the channel and zero the DAC immediately (don't wait
      // for the next laserTick). The fault state is exposed via FAULT? and
      // STATUS? — we deliberately don't print unsolicited serial output,
      // since the host driver is strict command/response and would
      // misinterpret a fault line as the reply to an in-flight query.
      cfg.laser[idx].enabled = 0;
      lrt[idx].ramp_ma       = 0.0f;
      mcp_set_channel(idx, 0);
      g_fault_latched[idx]   = 1;
      g_open_pending_since[idx] = 0;
      g_at_target_since[idx]    = 0;
    }
  } else {
    g_open_pending_since[idx] = 0;
  }
}

// ===================== THERMAL CONTROL =====================
static void thermSample(uint8_t ch) {
  uint8_t pin = (ch == 0) ? TH1_PIN : TH2_PIN;
  float adc = sampleAdc(pin);
  trt[ch].rawAdcF = adc;
  trt[ch].tempC = (adc < 2.0f || adc > 1021.0f) ? NAN : thermC(adc);
}

static void thermControl(uint8_t ch, float dtSec) {
  static uint32_t inBandStart[2] = {0, 0};
  static bool ready[2] = {false, false};

  trt[ch].coolOut = 0.0f;
  trt[ch].heatOut = 0.0f;
  trt[ch].error = 0.0f;

  if (millis() - startupMs < STARTUP_HOLD_MS || !cfg.therm[ch].enabled || isnan(trt[ch].tempC)) {
    trt[ch].heatIntegral = 0.0f;
    trt[ch].coolIntegral = 0.0f;
    ready[ch] = false; inBandStart[ch] = 0;
    if (ch == 0) digitalWrite(LED1_PIN, LOW); else digitalWrite(LED2_PIN, LOW);
    trt[ch].ledOn = false;
    return;
  }

  if (ch == 1) {
    // CH2: always-on cooling when enabled, LED when at/below setpoint
    bool led = !isnan(trt[1].tempC) && trt[1].tempC <= cfg.therm[1].setpointC;
    digitalWrite(LED2_PIN, led ? HIGH : LOW);
    trt[1].ledOn = led;
    trt[1].coolOut = 1.0f; // always full
    return;
  }

  // CH1: PI heat+cool control
  float error = cfg.therm[0].setpointC - trt[0].tempC;
  trt[0].error = error;
  float absErr = fabs(error);

  if (absErr <= cfg.therm[0].toleranceC) {
    if (inBandStart[0] == 0) inBandStart[0] = millis();
    if (!ready[0] && (millis() - inBandStart[0] >= READY_HOLD_MS)) ready[0] = true;
  } else if (absErr > (cfg.therm[0].toleranceC + READY_HYST_C)) {
    ready[0] = false; inBandStart[0] = 0;
  }
  digitalWrite(LED1_PIN, ready[0] ? HIGH : LOW);
  trt[0].ledOn = ready[0];

  // Cooling: when temp is above setpoint
  // NOTE: heater is disabled in control logic (matching working temp-ctrlr-test).
  // Heat gains are in config and SCPI for future use. To enable heating,
  // uncomment the heating block below and remove the heatOut=0 line.
  trt[0].heatOut = 0.0f;
  trt[0].heatIntegral = 0.0f;

  float errAbove = trt[0].tempC - cfg.therm[0].setpointC;
  if (errAbove <= 0.0f) {
    trt[0].coolOut = 0.0f;
    trt[0].coolIntegral *= COOL_DECAY;
    if (trt[0].coolIntegral < 0.0001f) trt[0].coolIntegral = 0.0f;
  } else {
    trt[0].coolIntegral += errAbove * dtSec;
    if (trt[0].coolIntegral > COOL_INTEG_MAX) trt[0].coolIntegral = COOL_INTEG_MAX;
    float out = cfg.therm[0].kpCool * errAbove + cfg.therm[0].kiCool * trt[0].coolIntegral;
    if (out > 1.0f) out = 1.0f;
    if (out < 0.0f) out = 0.0f;
    trt[0].coolOut = out;
  }

  /*  // HEATING (disabled — uncomment to enable heat+cool PI)
  float errBelow = cfg.therm[0].setpointC - trt[0].tempC;
  if (errBelow <= 0.0f) {
    trt[0].heatOut = 0.0f;
    trt[0].heatIntegral *= COOL_DECAY;
    if (trt[0].heatIntegral < 0.0001f) trt[0].heatIntegral = 0.0f;
  } else {
    trt[0].heatIntegral += errBelow * dtSec;
    if (trt[0].heatIntegral > COOL_INTEG_MAX) trt[0].heatIntegral = COOL_INTEG_MAX;
    float out = cfg.therm[0].kpHeat * errBelow + cfg.therm[0].kiHeat * trt[0].heatIntegral;
    if (out > 1.0f) out = 1.0f;
    if (out < 0.0f) out = 0.0f;
    trt[0].heatOut = out;
  }
  */
}

static void thermOutputs() {
  static uint32_t winStart = 0;
  uint32_t now = millis();
  if ((now - winStart) >= PWM_WINDOW_MS) winStart = now;
  uint32_t elapsed = now - winStart;

  // CH1: time-proportional with mutual exclusion (never both at once)
  bool c1Cool = false;
  bool c1Heat = false;
  if (cfg.therm[0].enabled && !isnan(trt[0].tempC)) {
    uint32_t coolOnTime = (uint32_t)(trt[0].coolOut * PWM_WINDOW_MS);
    uint32_t heatOnTime = (uint32_t)(trt[0].heatOut * PWM_WINDOW_MS);
    c1Cool = (elapsed < coolOnTime);
    c1Heat = (elapsed < heatOnTime);
    // Mutual exclusion
    if (c1Cool) c1Heat = false;
    if (c1Heat) c1Cool = false;
  }
  digitalWrite(CH1_PELTIER_PIN, c1Cool ? HIGH : LOW);
  digitalWrite(CH1_HEATER_PIN, c1Heat ? HIGH : LOW);

  // CH2: always on when enabled
  digitalWrite(CH2_PELTIER_PIN, (cfg.therm[1].enabled) ? HIGH : LOW);
}


// ===================== SCPI PARSER =====================
static const size_t CMD_BUF_SZ = 128;
static char cmdBuf[CMD_BUF_SZ];
static size_t cmdLen = 0;

static void toUpper(char *s) { while (*s) { *s = toupper((unsigned char)*s); s++; } }
static char* trimL(char *s) { while (*s == ' ' || *s == '\t') s++; return s; }
static void trimR(char *s) { int n = strlen(s); while (n > 0 && (s[n-1] == ' ' || s[n-1] == '\r' || s[n-1] == '\n')) s[--n] = '\0'; }

static void printF(float v, uint8_t d = 3) {
  if (isnan(v)) Serial.print(F("NAN")); else Serial.print(v, d);
}

static int parseLaserCh(const char *s) {
  // expects "CH1" .. "CH4" at current position
  if (s[0] != 'C' || s[1] != 'H') return -1;
  int n = s[2] - '0';
  return (n >= 1 && n <= 4) ? n : -1;
}

static int parseThermCh(const char *s) {
  if (s[0] != 'C' || s[1] != 'H') return -1;
  int n = s[2] - '0';
  return (n >= 1 && n <= 2) ? n : -1;
}

static void printStatus() {
  // Laser
  Serial.print(F("LASER:ARM=")); Serial.print(cfg.laser_armed);
  Serial.print(F(" MCP=")); Serial.print(g_mcp_ok ? F("OK") : F("MISS"));
  for (uint8_t i = 0; i < LASER_NUM_CH; i++) {
    Serial.print(F(" L")); Serial.print(i+1);
    Serial.print(F(":EN=")); Serial.print(cfg.laser[i].enabled);
    Serial.print(F(",MA=")); Serial.print(lrt[i].ramp_ma, 2);
    Serial.print(F("/")); Serial.print(cfg.laser[i].target_ma, 2);
    if (g_fault_latched[i]) Serial.print(F(",FAULT=OPEN"));
  }
  // Thermal
  for (uint8_t i = 0; i < 2; i++) {
    Serial.print(F(" T")); Serial.print(i+1);
    Serial.print(F(":T=")); printF(trt[i].tempC, 2);
    Serial.print(F(",SET=")); Serial.print(cfg.therm[i].setpointC, 1);
    Serial.print(F(",EN=")); Serial.print(cfg.therm[i].enabled);
    Serial.print(F(",COOL=")); Serial.print(trt[i].coolOut * 100.0f, 0);
    Serial.print(F("%"));
    Serial.print(F(",HEAT=")); Serial.print(trt[i].heatOut * 100.0f, 0);
    Serial.print(F("%"));
  }
  Serial.println();
}

static void handleLaser(const char *rest) {
  // rest points after "LASER:"
  if (strcmp(rest, "ARM?") == 0) { Serial.println(cfg.laser_armed); return; }
  if (strncmp(rest, "ARM ", 4) == 0) {
    int v = atoi(rest + 4);
    if (v) {
      cfg.laser_armed = 1;
      for (uint8_t i = 0; i < LASER_NUM_CH; i++) {
        cfg.laser[i].enabled     = 0;
        lrt[i].ramp_ma           = 0.0f;
        g_open_pending_since[i]  = 0;
        g_at_target_since[i]     = 0;
        g_fault_latched[i]       = 0;
      }
      mcp_fast_write(0, 0, 0, 0);
      digitalWrite(KILL_PIN, HIGH);
    } else { laserForceOff(); }
    Serial.println(F("OK")); return;
  }
  if (strcmp(rest, "CONF?") == 0) {
    Serial.print(F("ARM=")); Serial.print(cfg.laser_armed);
    Serial.print(F(" IMAX=")); Serial.println(I_MAX_MA, 2);
    for (uint8_t i = 0; i < LASER_NUM_CH; i++) {
      Serial.print(F("CH")); Serial.print(i+1);
      Serial.print(F(" EN=")); Serial.print(cfg.laser[i].enabled);
      Serial.print(F(" TGT=")); Serial.print(cfg.laser[i].target_ma, 3); Serial.print(F("mA"));
      Serial.print(F(" RAMPMS=")); Serial.println(cfg.laser[i].ramp_ms);
    }
    return;
  }
  if (strcmp(rest, "STAT?") == 0) {
    for (uint8_t i = 0; i < LASER_NUM_CH; i++) {
      Serial.print(F("CH")); Serial.print(i+1);
      Serial.print(F(" EN=")); Serial.print(cfg.laser[i].enabled);
      Serial.print(F(" RAMP=")); Serial.print(lrt[i].ramp_ma, 3); Serial.println(F("mA"));
    }
    return;
  }
  if (strcmp(rest, "MCP?") == 0) {
    if (!g_mcp_ok) { Serial.println(F("ERR:NO_MCP")); return; }
    Serial.println(F("OK")); return; // simplified — no EEPROM readback on Nano
  }
  if (strcmp(rest, "I2C:SCAN?") == 0) {
    for (int a = 1; a < 127; a++) {
      Wire.beginTransmission(a);
      if (Wire.endTransmission() == 0) { Serial.print(F("0x")); if (a < 16) Serial.print('0'); Serial.println(a, HEX); }
    }
    return;
  }

  // Per-channel: LASER:CH<n>:<cmd>
  int ch = parseLaserCh(rest);
  if (ch < 0) { Serial.println(F("ERR")); return; }
  uint8_t idx = ch - 1;
  const char *sub = rest + 3; // skip "CHn"
  if (*sub == ':') sub++;     // skip the colon after CHn

  if (strcmp(sub, "EN?") == 0) { Serial.println(cfg.laser[idx].enabled); return; }
  if (strncmp(sub, "EN ", 3) == 0) {
    uint8_t newEn = atoi(sub + 3) ? 1 : 0;
    // Re-enabling a channel silently clears the fault latch — the GUI sees
    // the state change via the next FAULT? poll. No unsolicited print here
    // because it would get parsed as this command's reply instead of "OK".
    if (newEn) g_fault_latched[idx] = 0;
    cfg.laser[idx].enabled = newEn;
    lrt[idx].ramp_ma = 0.0f;
    g_open_pending_since[idx] = 0;
    g_at_target_since[idx]    = 0;
    Serial.println(F("OK")); return;
  }
  if (strcmp(sub, "MA?") == 0) { Serial.println(cfg.laser[idx].target_ma, 3); return; }
  if (strncmp(sub, "MA ", 3) == 0) {
    float v = atof(sub + 3);
    if (v < 0.0f) v = 0.0f;
    if (v > I_MAX_MA) v = I_MAX_MA;
    cfg.laser[idx].target_ma = v;
    // Target changed — reset open-detect settling clock so we don't trip on
    // a valid ramp-down before the new target is reached.
    g_at_target_since[idx]    = 0;
    g_open_pending_since[idx] = 0;
    Serial.println(F("OK")); return;
  }
  if (strcmp(sub, "RAMP?") == 0) { Serial.println(cfg.laser[idx].ramp_ms); return; }
  if (strcmp(sub, "RAMP:MA?") == 0) { Serial.println(lrt[idx].ramp_ma, 3); return; }
  if (strncmp(sub, "RAMP ", 5) == 0) {
    long ms = atol(sub + 5);
    if (ms < 0) ms = 0;
    if (ms > RAMP_MS_MAX) ms = RAMP_MS_MAX;
    cfg.laser[idx].ramp_ms = (uint16_t)ms;
    Serial.println(F("OK")); return;
  }
  // Fault state: 1 if the open-diode detector auto-disabled this channel
  // since the last explicit re-enable. Cleared by re-enabling, RESETCFG,
  // or FAULT:CLEAR.
  if (strcmp(sub, "FAULT?") == 0) { Serial.println(g_fault_latched[idx]); return; }
  if (strcmp(sub, "FAULT:CLEAR") == 0) {
    g_fault_latched[idx] = 0;
    Serial.println(F("OK")); return;
  }
  // Feedback ADC: read measured current through sense resistor
  // Reports 0 when laser is disarmed (ADC inputs float with kill FET off)
  if (strcmp(sub, "FB?") == 0) {
    if (!cfg.laser_armed) { Serial.println(F("0.000")); return; }
    Serial.println(sampleLaserFbMa(idx), 3); return;
  }
  if (strcmp(sub, "FB:RAW?") == 0) {
    if (!cfg.laser_armed) { Serial.println(F("0.0")); return; }
    analogReference(INTERNAL);
    analogRead(FB_PIN[idx]);
    delayMicroseconds(ADC_QUIET_US);
    float adc = sampleAdc(FB_PIN[idx]);
    analogReference(DEFAULT);
    analogRead(TH1_PIN);
    Serial.println(adc, 1); return;
  }
  Serial.println(F("ERR"));
}

static void handleTherm(const char *rest) {
  // rest points after "THERM:"
  int ch = parseThermCh(rest);
  if (ch < 0) { Serial.println(F("ERR")); return; }
  uint8_t idx = ch - 1;
  const char *sub = rest + 3; // skip "CHn"
  if (*sub == ':') sub++;     // skip the colon after CHn

  if (strcmp(sub, "T?") == 0) { printF(trt[idx].tempC, 3); Serial.println(); return; }
  if (strcmp(sub, "RAW?") == 0) { Serial.println((int)lroundf(trt[idx].rawAdcF)); return; }
  if (strcmp(sub, "TSET?") == 0) { Serial.println(cfg.therm[idx].setpointC, 3); return; }
  if (strncmp(sub, "TSET ", 5) == 0) {
    cfg.therm[idx].setpointC = atof(sub + 5);
    trt[idx].coolIntegral = 0.0f; trt[idx].coolOut = 0.0f;
    trt[idx].heatIntegral = 0.0f; trt[idx].heatOut = 0.0f;
    Serial.println(F("OK")); return;
  }
  if (strcmp(sub, "TOL?") == 0) { Serial.println(cfg.therm[idx].toleranceC, 3); return; }
  if (strncmp(sub, "TOL ", 4) == 0) {
    float v = atof(sub + 4); if (v < 0.0f) v = 0.0f;
    cfg.therm[idx].toleranceC = v;
    Serial.println(F("OK")); return;
  }
  if (strcmp(sub, "KP?") == 0) { Serial.println(cfg.therm[idx].kpCool, 6); return; }
  if (strncmp(sub, "KP ", 3) == 0) {
    float v = atof(sub + 3);
    cfg.therm[idx].kpHeat = v;
    cfg.therm[idx].kpCool = v;
    Serial.println(F("OK")); return;
  }
  if (strcmp(sub, "KI?") == 0) { Serial.println(cfg.therm[idx].kiCool, 6); return; }
  if (strncmp(sub, "KI ", 3) == 0) {
    float v = atof(sub + 3);
    cfg.therm[idx].kiHeat = v;
    cfg.therm[idx].kiCool = v;
    Serial.println(F("OK")); return;
  }
  if (strcmp(sub, "KPH?") == 0) { Serial.println(cfg.therm[idx].kpHeat, 6); return; }
  if (strncmp(sub, "KPH ", 4) == 0) { cfg.therm[idx].kpHeat = atof(sub + 4); Serial.println(F("OK")); return; }
  if (strcmp(sub, "KIH?") == 0) { Serial.println(cfg.therm[idx].kiHeat, 6); return; }
  if (strncmp(sub, "KIH ", 4) == 0) { cfg.therm[idx].kiHeat = atof(sub + 4); Serial.println(F("OK")); return; }
  if (strcmp(sub, "KPC?") == 0) { Serial.println(cfg.therm[idx].kpCool, 6); return; }
  if (strncmp(sub, "KPC ", 4) == 0) { cfg.therm[idx].kpCool = atof(sub + 4); Serial.println(F("OK")); return; }
  if (strcmp(sub, "KIC?") == 0) { Serial.println(cfg.therm[idx].kiCool, 6); return; }
  if (strncmp(sub, "KIC ", 4) == 0) { cfg.therm[idx].kiCool = atof(sub + 4); Serial.println(F("OK")); return; }
  if (strcmp(sub, "ON") == 0) {
    cfg.therm[idx].enabled = 1;
    trt[idx].coolIntegral = 0.0f; trt[idx].coolOut = 0.0f;
    trt[idx].heatIntegral = 0.0f; trt[idx].heatOut = 0.0f;
    Serial.println(F("OK")); return;
  }
  if (strcmp(sub, "OFF") == 0) {
    cfg.therm[idx].enabled = 0;
    trt[idx].coolIntegral = 0.0f; trt[idx].coolOut = 0.0f;
    trt[idx].heatIntegral = 0.0f; trt[idx].heatOut = 0.0f;
    if (idx == 0) { digitalWrite(CH1_PELTIER_PIN, LOW); digitalWrite(CH1_HEATER_PIN, LOW); digitalWrite(LED1_PIN, LOW); }
    else { digitalWrite(CH2_PELTIER_PIN, LOW); digitalWrite(LED2_PIN, LOW); }
    trt[idx].ledOn = false;
    Serial.println(F("OK")); return;
  }
  if (strcmp(sub, "EN?") == 0) { Serial.println(cfg.therm[idx].enabled); return; }
  if (strcmp(sub, "LED?") == 0) { Serial.println(trt[idx].ledOn ? 1 : 0); return; }
  Serial.println(F("ERR"));
}

static void handleCommand(char *line) {
  trimR(line);
  char *s = trimL(line);
  toUpper(s);
  if (!*s) return;

  // Strip optional leading colon for compatibility
  if (*s == ':') s++;

  if (strcmp(s, "*IDN?") == 0 || strcmp(s, "IDN?") == 0) {
    Serial.print(F("STONEDCODER,LASER-THERMAL-NANO,7.1,(MCP="));
    Serial.print(g_mcp_ok ? F("OK") : F("MISS"));
    Serial.println(F(")"));
    return;
  }
  if (strcmp(s, "STATUS?") == 0) { printStatus(); return; }
  if (strcmp(s, "SAVE") == 0)     { saveConfig(); Serial.println(F("OK")); return; }
  if (strcmp(s, "LOAD") == 0)     { loadConfig(); resetRuntime(); Serial.println(F("OK")); return; }
  if (strcmp(s, "RESETCFG") == 0) { setDefaults(); saveConfig(); resetRuntime(); Serial.println(F("OK")); return; }

  if (strncmp(s, "LASER:", 6) == 0) { handleLaser(s + 6); return; }
  if (strncmp(s, "THERM:", 6) == 0) { handleTherm(s + 6); return; }

  Serial.println(F("ERR"));
}

static void pollSerial() {
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\n' || c == '\r') {
      if (cmdLen > 0) { cmdBuf[cmdLen] = '\0'; handleCommand(cmdBuf); cmdLen = 0; }
    } else if (cmdLen < CMD_BUF_SZ - 1) {
      cmdBuf[cmdLen++] = c;
    } else { cmdLen = 0; Serial.println(F("ERR")); }
  }
}

// ===================== SETUP / LOOP =====================
void setup() {
  pinMode(KILL_PIN, OUTPUT);        digitalWrite(KILL_PIN, LOW);
  pinMode(CH1_PELTIER_PIN, OUTPUT); digitalWrite(CH1_PELTIER_PIN, LOW);
  pinMode(CH2_PELTIER_PIN, OUTPUT); digitalWrite(CH2_PELTIER_PIN, LOW);
  pinMode(CH1_HEATER_PIN, OUTPUT);  digitalWrite(CH1_HEATER_PIN, LOW);
  pinMode(LED1_PIN, OUTPUT);        digitalWrite(LED1_PIN, LOW);
  pinMode(LED2_PIN, OUTPUT);        digitalWrite(LED2_PIN, LOW);

  Serial.begin(500000);
  Wire.begin();
  Wire.setClock(I2C_HZ);

  g_mcp_ok = mcp_init();
  loadConfig();
  cfg.laser_armed = 0;  // never boot armed — safety
  resetRuntime();
  startupMs = millis();

  Serial.print(F("LASER-THERMAL-NANO,7.1,MCP="));
  Serial.print(g_mcp_ok ? F("OK") : F("MISS"));
  Serial.println(F(" READY"));
}

void loop() {
  static uint32_t lastLaser = 0, lastTherm = 0, lastOpen = 0;
  uint32_t now = millis();

  pollSerial();

  // Laser control at 100Hz
  if ((now - lastLaser) >= LASER_CTRL_MS) {
    uint32_t dt = now - lastLaser;
    lastLaser = now;
    laserTick(dt);
  }

  // Open-diode / lost-current fault detection — one channel per tick,
  // ~5Hz total so each channel is sampled roughly every 800ms.
  if ((now - lastOpen) >= OPEN_DETECT_MS) {
    lastOpen = now;
    openDetectTick();
  }

  // Thermal control at 4Hz
  if ((now - lastTherm) >= THERM_CTRL_MS) {
    float dtSec = (lastTherm == 0) ? 0.25f : ((now - lastTherm) / 1000.0f);
    lastTherm = now;
    thermSample(0);
    thermSample(1);
    thermControl(0, dtSec);
    thermControl(1, dtSec);
  }

  thermOutputs();
}
