#define XY2_EXTERNAL_DIFFERENTIAL_DRIVER true
#include "XY2_100.h"
#include <string.h>
#include <stdlib.h>
// #include <SPI.h>
// #include <SoftwareSPI.h>
#include <AD9833.h>
#include <serial.h>
#include <hardware/adc.h>  // for direct adc_read() — ~4x faster than analogRead()
// known good original
// #define default_clock 15, 14   // CLOCK  +, -
// #define default_syn   12, 13   // SYNC   +, -
// #define default_x     10, 11   // X chan +, -
// #define default_y      8,  9   // Y chan +, -

//board with diff driver
#define default_clock 16   // CLOCK
#define default_syn   17   // SYNC
#define default_x     14   // X chan
#define default_y     15   // Y chan


#define DDS_SCK          11
#define DDS_MOSI         10
#define AD9833_FSYNC_PIN 9
// #define AD9833_FSYNC_PIN 10
// 

// #define default_clock  19,16   // CLOCK  +, -
// #define default_syn   18 ,17 // SYNC   +, -
// #define default_x     12, 14  // X chan +, -
// #define default_y     13 ,15  // Y chan +, -



// #define default_clock 14  // CLOCK  +, -
// #define default_syn   12     // SYNC   +, -
// #define default_x     11   // X chan +, -
// #define default_y      9   // Y chan +, -

#define default_pins  default_clock, default_syn, default_x, default_y


// Optional: configure how many pixels per STEP call if host omits an argument
static uint16_t g_stepBudgetDefault = 64;


void pollSerialCommands();

XY2_100 *galvo;
#define LASER_ENABLE  1
// ----------------- Scan parameters (defaults from your code) -----------------
uint32_t X_MIN = 16000;
uint32_t X_MAX = X_MIN + 4000;
uint32_t Y_MIN = 1000;
uint32_t Y_MAX = Y_MIN + 4000;


// Step size in "DAC units" per pixel
uint32_t X_STEP = 40;
uint32_t Y_STEP = 40;

// Dwell (XY2_100 library tick units) per pixel
uint32_t PIXEL_DWELL_TICKS = 40;
uint32_t FRAME_PAUSE_TICKS = 20000;  // not currently used, but configurable


const int RETURN_SENSE_ADC_PIN = A0;
const int TRANSMIT_SENSE_ADC_PIN = A1;
const int LOCKIN_ADC_PIN = A2;
static const uint8_t ADC_PINS[] = { A0, A1, A2 };

// const int ADC_PIN = A0;

#define ENABLE_LASER_PIN 1
#define GLITCH_TRIGGER 5

// ----------------- Scan control state -----------------
bool continuousScan = false;
bool singleFrameRequest = false;
bool glitchScan = false;
bool centerscan = false;
bool debugscan = false;
bool abortFlag = false;
unsigned long lastHostActivity = 0;  // millis() of last byte received from host
const unsigned long HOST_TIMEOUT_MS = 5000;  // abort scan if host silent for 5s
bool laserArmed = false;

// ----------------- Serial command buffer -----------------
static char cmdBuf[64];
static uint8_t cmdLen = 0;



// #define AD9833_FSYNC_PIN 10
uint8_t MOD_WAVE = AD9833_SQUARE2;
bool MOD_ENABLED = false;
uint32_t MOD_FREQ_HZ = 4000;
// AD9833 dds(AD9833_FSYNC_PIN);
AD9833 dds(AD9833_FSYNC_PIN, DDS_MOSI, DDS_SCK);

void init_modulator()
{
    pinMode(AD9833_FSYNC_PIN, OUTPUT);
    digitalWrite(AD9833_FSYNC_PIN, HIGH);

    // SPI.setSCK(AD9833_FSYNC_PIN);
    // SPI.setTX(DDS_MOSI);
//    SPI.begin();
   dds.begin();

   dds.setWave(AD9833_SQUARE1);   // or AD9833_SQUARE2
   dds.setFrequency(4000);        // 4 kHz
    dds.setPowerMode(AD9833_PWR_ON);
}

void mod_apply()
{
  dds.setWave(MOD_WAVE);
  dds.setFrequency(MOD_FREQ_HZ);

  if (MOD_ENABLED) dds.setPowerMode(AD9833_PWR_ON);
  else             dds.setPowerMode(AD9833_PWR_DISABLE_ALL);
}

void mod_set_freq(float f)
{
    dds.setFrequency(f);
}

void mod_enable(bool en)
{
    if (en) dds.setPowerMode(AD9833_PWR_ON);
    else    dds.setPowerMode(AD9833_PWR_DISABLE_ALL);
}

// ----------------- Helpers -----------------
inline void sendU16(uint16_t v) {
  Serial.write((uint8_t)(v & 0xFF));
  Serial.write((uint8_t)((v >> 8) & 0xFF));
}

uint32_t parseUint(const char *s) {
  return (uint32_t)strtoul(s, NULL, 0);  // supports decimal/hex
}

// Move galvo to XY and report position
void setXYAndReport(uint32_t x, uint32_t y) {
  galvo->setXY(x, y);
  Serial.print("POS ");
  Serial.print(x);
  Serial.print(' ');
  Serial.println(y);
}

enum IntegrateMode : uint8_t { MODE_SUM = 0, MODE_MEAN = 1 };
volatile IntegrateMode integrateMode = MODE_SUM;  // default: SUM gives higher SNR

// Dark offset subtraction: subtract this from each ADC sample before accumulation.
// Number of dwell periods to wait (no sampling) at the start of each scan line.
// Allows galvo to settle before acquisition begins. Set via LINE_SETTLE:N command.
volatile uint8_t lineSettlePeriods = 64;
volatile uint16_t darkOffset[3] = {0, 0, 0};  // per-channel dark offset in ADC counts

// Park position: galvo coordinates to move to after each scan.
// Default 0,0 is outside the optical path — safe for biological samples.
// Set via PARK:XY <x> <y>. Used for dark sampling and post-scan safety.
volatile uint16_t parkX = 0;
volatile uint16_t parkY = 0;

// Multi-channel scan: bitmask of ADC pins to sample (1=A0, 2=A1, 4=A2)
volatile uint8_t scanChannelMask = 1;  // default: A0 only

bool rectScan = false;          // continuous rectangle scan
bool rectOnceRequest = false;   // one rectangle trace

// --- add helpers (place near other scan funcs) ---
static inline void dwellTicks(uint32_t ticks) {
  // Your integrateDuringDwell uses micros(), but your "ticks" are whatever you tuned.
  // Keep behavior consistent with rasterScanBinary (it passes dwellTicks here).
  integrateDuringDwell(ticks);
}

// Trace one axis-aligned segment with steps and a guaranteed final endpoint.
static void traceH(uint32_t y, uint32_t x0, uint32_t x1, uint32_t xStep, uint32_t dwell) {
  if (xStep == 0) xStep = 1;

  if (x0 <= x1) {
    for (uint32_t x = x0; x <= x1; x += xStep) {
      galvo->setXY(x, y);
      dwellTicks(dwell);
      if (x1 - x < xStep) break; // avoid overflow / ensure we finish cleanly
    }
    galvo->setXY(x1, y);
    dwellTicks(dwell);
  } else {
    for (uint32_t x = x0; x >= x1; x -= xStep) {
      galvo->setXY(x, y);
      dwellTicks(dwell);
      if (x - x1 < xStep) break;
      if (x < xStep) break; // safety
    }
    galvo->setXY(x1, y);
    dwellTicks(dwell);
  }
}

static void traceV(uint32_t x, uint32_t y0, uint32_t y1, uint32_t yStep, uint32_t dwell) {
  if (yStep == 0) yStep = 1;

  if (y0 <= y1) {
    for (uint32_t y = y0; y <= y1; y += yStep) {
      galvo->setXY(x, y);
      dwellTicks(dwell);
      if (y1 - y < yStep) break;
    }
    galvo->setXY(x, y1);
    dwellTicks(dwell);
  } else {
    for (uint32_t y = y0; y >= y1; y -= yStep) {
      galvo->setXY(x, y);
      dwellTicks(dwell);
      if (y - y1 < yStep) break;
      if (y < yStep) break;
    }
    galvo->setXY(x, y1);
    dwellTicks(dwell);
  }
}

// Scan the perimeter of the configured scan rectangle:
// (xMin,yMin)->(xMax,yMin)->(xMax,yMax)->(xMin,yMax)->(xMin,yMin)
void scanRectanglePerimeter(uint32_t xMin, uint32_t xMax,
                            uint32_t yMin, uint32_t yMax,
                            uint32_t xStep, uint32_t yStep,
                            uint32_t dwell)
{
  if (xMin > xMax) { uint32_t t = xMin; xMin = xMax; xMax = t; }
  if (yMin > yMax) { uint32_t t = yMin; yMin = yMax; yMax = t; }

  // start corner + settle
  galvo->setXY(xMin, yMin);
  dwellTicks(dwell);

  // bottom edge
  traceH(yMin, xMin, xMax, xStep, dwell);
  // right edge
  traceV(xMax, yMin, yMax, yStep, dwell);
  // top edge (right->left)
  traceH(yMax, xMax, xMin, xStep, dwell);
  // left edge (top->bottom)
  traceV(xMin, yMax, yMin, yStep, dwell);
}


uint32_t integrateDuringDwell(uint32_t dwellTicks) {
  // dwellTicks = number of ADC sample iterations per pixel.
  // Fixed count gives deterministic per-pixel signal accumulation —
  // no jitter from USB/timer interrupts.
  uint32_t iters = dwellTicks;
  if (iters == 0) iters = 1;

  // Fast path: use RP2040 SDK adc_read() directly (~2us/read) instead of
  // Arduino's analogRead() (~8-10us/read with wrapper overhead).
  adc_select_input(RETURN_SENSE_ADC_PIN - 26);  // A0=GP26→input 0, A1→1, A2→2

  uint32_t acc = 0;
  for (uint32_t i = 0; i < iters; i++) {
    uint16_t raw = adc_read();  // 12-bit result, matches analogReadResolution(12)
    acc += (raw > darkOffset[0]) ? (uint32_t)(raw - darkOffset[0]) : 0;
  }
  if (integrateMode == MODE_SUM)
    return acc;
  return acc / iters;
}

// Multi-channel: fills vals[] for each active channel in scanChannelMask
static uint8_t countScanChannels() {
  uint8_t n = 0;
  for (uint8_t i = 0; i < 3; i++) if (scanChannelMask & (1 << i)) n++;
  return n ? n : 1;
}

static void integrateDwellMulti(uint32_t dwellTicks, uint16_t *vals) {
  uint32_t iters = dwellTicks;
  if (iters == 0) iters = 1;

  uint8_t nCh = 0;
  uint8_t pins[3];
  for (uint8_t i = 0; i < 3; i++) {
    if (scanChannelMask & (1 << i)) pins[nCh++] = ADC_PINS[i];
  }
  if (nCh == 0) { pins[0] = ADC_PINS[0]; nCh = 1; }

  uint32_t acc[3] = {0, 0, 0};
  for (uint32_t i = 0; i < iters; i++) {
    for (uint8_t c = 0; c < nCh; c++) {
      uint16_t raw = analogRead(pins[c]);
      acc[c] += (raw > darkOffset[c]) ? (uint32_t)(raw - darkOffset[c]) : 0;
    }
  }

  for (uint8_t c = 0; c < nCh; c++) {
    uint32_t v = (integrateMode == MODE_SUM) ? acc[c] : (acc[c] / iters);
    vals[c] = (v > 0xFFFF) ? 0xFFFF : (uint16_t)v;
  }
}

void pointScanCenter(uint32_t xMin, uint32_t xMax,
                     uint32_t yMin, uint32_t yMax)
{
  // Center between endpoints with integer rounding (avoids overflow).
  uint32_t xC = xMin + ((xMax - xMin) >> 1);
  uint32_t yC = yMin + ((yMax - yMin) >> 1);
  Serial.print(xC);
  Serial.print(" ,");
  Serial.println(yC);
  galvo->setXY(xC, yC);
}

void rasterScanBinary(uint32_t xMin, uint32_t xMax,
                      uint32_t yMin, uint32_t yMax,
                      uint32_t xStep, uint32_t yStep,
                      uint32_t dwellTicks)
{
  if (xStep == 0) xStep = 1;
  if (yStep == 0) yStep = 1;

  uint16_t width  = (uint16_t)((xMax - xMin) / xStep + 1);
  uint16_t height = (uint16_t)((yMax - yMin) / yStep + 1);
  uint8_t nCh = countScanChannels();

  // Fixed chunk buffer — fits any resolution, flushes when full.
  // 512 bytes = 8 full USB packets, good balance of RAM vs throughput.
  static uint8_t txBuf[512];
  uint16_t txPos = 0;
  Serial.write((uint8_t)0xF0);
  sendU16(width);
  sendU16(height);
  Serial.write((uint8_t)nCh);

  for (uint32_t y = yMin; (y <= yMax) && abortFlag==false; y += yStep) {

    galvo->setXY(xMin, y);
    // Settle: wait N microseconds for galvo to reach position at row start.
    // Fixed-us (not scaled by dwell) so settle time is predictable regardless
    // of dwell setting.
    const uint16_t SETTLE_US_PER_PERIOD = 10;
    for (uint16_t s = 0; s < lineSettlePeriods; s++) {
      delayMicroseconds(SETTLE_US_PER_PERIOD);
    }

    for (uint32_t x = xMin; (x <= xMax) && abortFlag==false; x += xStep) {
      galvo->setXY(x, y);

      uint16_t vals[3];
      if (nCh == 1) {
        // Fast path: single channel. integrateDuringDwell is ~10-15% faster
        // per loop iteration than the multi-channel version, giving more
        // consistent sample counts at short dwell times.
        uint32_t v = integrateDuringDwell(dwellTicks);
        vals[0] = (v > 0xFFFF) ? 0xFFFF : (uint16_t)v;
      } else {
        integrateDwellMulti(dwellTicks, vals);
      }

      for (uint8_t c = 0; c < nCh; c++) {
        txBuf[txPos++] = (uint8_t)(vals[c] & 0xFF);
        txBuf[txPos++] = (uint8_t)((vals[c] >> 8) & 0xFF);

        if (txPos >= sizeof(txBuf)) {
          Serial.write(txBuf, txPos);
          txPos = 0;
        }
      }
    }

    // Flush at end of each row to keep Python's row-at-a-time reader happy
    if (txPos > 0) {
      Serial.write(txBuf, txPos);
      txPos = 0;
    }
    // Process pending host commands (e.g. ABORT) AFTER row completes —
    // not before, because variable USB processing time at row start causes
    // row-to-row pixel alignment jitter.
    pollSerialCommands();
  }

  Serial.write((uint8_t)0xF1);
  galvo->setXY(parkX, parkY);  // park beam outside scan area
}

static inline void sendU32(uint32_t v) {
  Serial.write((uint8_t)(v & 0xFF));
  Serial.write((uint8_t)((v >> 8) & 0xFF));
  Serial.write((uint8_t)((v >> 16) & 0xFF));
  Serial.write((uint8_t)((v >> 24) & 0xFF));
}

void rasterScanGlitch(uint32_t xMin, uint32_t xMax,
                      uint32_t yMin, uint32_t yMax,
                      uint32_t xStep, uint32_t yStep,
                      uint32_t dwellTicksPerPixel)
{
  if (xStep == 0) xStep = 1;
  if (yStep == 0) yStep = 1;

  uint16_t width  = (uint16_t)((xMax - xMin) / xStep + 1);
  uint16_t height = (uint16_t)((yMax - yMin) / yStep + 1);

  Serial.write((uint8_t)0xF0);
  sendU16(width);
  sendU16(height);
  Serial.write((uint8_t)1);  // glitch scan: always single channel

  bool     in_segment = false;
  uint32_t seg_start_idx = 0;
  uint32_t last_idx = 0;

  uint32_t row = 0;
  for (uint32_t y = yMin; (y <= yMax) && !abortFlag; y += yStep, row++) {

    // move to start-of-line
    galvo->setXY(xMin, y);
    integrateDuringDwell(dwellTicksPerPixel);

    uint32_t col = 0;
    uint32_t x   = xMin;

    while ((x <= xMax) && !abortFlag) {

      // park at this pixel position
      galvo->setXY(x, y);

      uint32_t idx  = row * (uint32_t)width + col;
      bool trig = (digitalRead(GLITCH_TRIGGER) != LOW);

      if (!trig) {
        // close any open segment when window ends
        if (in_segment) {
          Serial.write((uint8_t)0xE0);
          sendU32(seg_start_idx);
          sendU32(last_idx);
          in_segment = false;
        }

        // WAIT here until trigger becomes HIGH (or abort)
        while ((digitalRead(GLITCH_TRIGGER) == LOW) && !abortFlag) {
          pollSerialCommands();
          galvo->tick();          // keep XY2 serviced
        }
        // do not advance x/col; re-evaluate trig at same pixel
        continue;
      }

      // trig HIGH: we are "inside the window", so advance scan
      if (!in_segment) {
        seg_start_idx = idx;
        in_segment = true;
      }

      laser_pulse(PIXEL_DWELL_TICKS);
      last_idx = idx;

      integrateDuringDwell(dwellTicksPerPixel);

      // advance to next pixel ONLY while in-window
      x += xStep;
      col++;
    }
  }

  if (in_segment) {
    Serial.write((uint8_t)0xE0);
    sendU32(seg_start_idx);
    sendU32(last_idx);
    in_segment = false;
  }

  Serial.write((uint8_t)0xF1);
  galvo->setXY(parkX, parkY);  // park beam outside scan area
}

static uint32_t g_testFrameCounter = 0;

// Pattern with ROI-visibility aids:
// - fixed coordinate ramps (so absolute position is visible)
// - frame-flipping checker (refresh visibility)
// - heavy outer frame border (full-frame extent)
// - center crosshair (orientation)
// - repeated "tile" micro-borders (lets you see cropping at any ROI size)
static inline uint16_t testPattern16(uint32_t xIdx, uint32_t yIdx,
                                     uint32_t width, uint32_t height,
                                     uint32_t frame)
{
  // ---------- absolute ramps (encode position) ----------
  // Make ramps depend on absolute x/y so any crop shows different numbers.
  uint32_t xr = (width  > 1) ? (xIdx * 255u) / (width  - 1) : 0;
  uint32_t yr = (height > 1) ? (yIdx * 255u) / (height - 1) : 0;

  uint16_t v = (uint16_t)((yr << 8) | xr);

  // ---------- refresh checker (frame-alternating polarity) ----------
  uint32_t chk = ((xIdx >> 3) ^ (yIdx >> 3)) & 1u;
  chk ^= (frame & 1u);
  if (chk) v ^= 0xFFFFu;

  // ---------- strong full-frame border ----------
  // Thick border makes it obvious when you're seeing the whole frame vs a crop.
  const uint32_t border = 6;
  if (xIdx < border || yIdx < border ||
      xIdx >= (width  - border) ||
      yIdx >= (height - border)) {
    return 0xFFFFu; // white border
  }

  // ---------- center crosshair ----------
  if (xIdx == (width / 2) || yIdx == (height / 2)) {
    return 0x0000u; // black crosshair for contrast against border
  }

  // ---------- ROI/crop visibility grid ----------
  // Add repeating tile boundaries. When you crop, the phase shifts and
  // you immediately see different tile edge placement.
  // 64px tiles with a 2px edge.
  const uint32_t tile = 64;
  const uint32_t edge = 2;
  if ((xIdx % tile) < edge || (yIdx % tile) < edge) {
    return 0xF800u; // "red-ish" marker in RGB565 if you're using it as intensity;
                    // if pure intensity, it's just a high value pattern.
  }

  // ---------- corner fiducials (orientation) ----------
  // Unique markers near each corner inside the border.
  if (xIdx < (border + 16) && yIdx < (border + 16)) return 0x07E0u; // TL
  if (xIdx > (width - border - 17) && yIdx < (border + 16)) return 0x001Fu; // TR
  if (xIdx < (border + 16) && yIdx > (height - border - 17)) return 0xFFE0u; // BL
  if (xIdx > (width - border - 17) && yIdx > (height - border - 17)) return 0xF81Fu; // BR

  return v;
}

void emitTestFrameBinary(uint32_t width, uint32_t height)
{
  if (width  == 0) width  = 1;
  if (height == 0) height = 1;
  if (width  > 65535u) width  = 65535u;
  if (height > 65535u) height = 65535u;

  uint32_t frame = g_testFrameCounter++;

  Serial.write((uint8_t)0xF0);
  sendU16((uint16_t)width);
  sendU16((uint16_t)height);
  Serial.write((uint8_t)1);  // test pattern: always single channel

  for (uint32_t y = 0; y < height; y++) {
    for (uint32_t x = 0; x < width; x++) {
      sendU16(testPattern16(x, y, width, height, frame));
    }
  }

  Serial.write((uint8_t)0xF1);
  galvo->setXY(parkX, parkY);  // park beam outside scan area
}

void laser_pulse(uint32_t time_us){

    if(laserArmed)
      digitalWrite(ENABLE_LASER_PIN, HIGH);
    delay(time_us);
    digitalWrite(ENABLE_LASER_PIN, LOW);
  // laserArmed = false
}

// Optional: same idea, but matches your scan loop API.
// Uses computed discrete raster dimensions so your host sees exactly what it expects.
void emitTestFrameForRasterParams(uint32_t xMin, uint32_t xMax,
                                  uint32_t yMin, uint32_t yMax,
                                  uint32_t xStep, uint32_t yStep)
{
  if (xStep == 0) xStep = 1;
  if (yStep == 0) yStep = 1;

  uint32_t width  = (xMax - xMin) / xStep + 1;
  uint32_t height = (yMax - yMin) / yStep + 1;

  emitTestFrameBinary(width, height);
}

// ----------------- Command handling -----------------
void printConfig() {
  Serial.println("CONF");
  Serial.print("X_MIN "); Serial.println(X_MIN);
  Serial.print("X_MAX "); Serial.println(X_MAX);
  Serial.print("Y_MIN "); Serial.println(Y_MIN);
  Serial.print("Y_MAX "); Serial.println(Y_MAX);
  Serial.print("X_STEP "); Serial.println(X_STEP);
  Serial.print("Y_STEP "); Serial.println(Y_STEP);
  Serial.print("DWELL "); Serial.println(PIXEL_DWELL_TICKS);
  Serial.print("FRAME_PAUSE "); Serial.println(FRAME_PAUSE_TICKS);
  Serial.print("SCAN_CONT "); Serial.println(continuousScan ? 1 : 0);
  Serial.print("INTEG_MODE "); Serial.println(integrateMode == MODE_SUM ? "SUM" : "MEAN");
}

void handleCommand(char *line) {
  while (*line == ' ' || *line == '\t') line++;
  if (*line == '\0') return;

  for (char *p = line; *p; ++p) {
    if (*p >= 'a' && *p <= 'z') *p = *p - 'a' + 'A';
  }

  char *cmd  = strtok(line, " \t");
  if (!cmd) return;
  char *arg1 = strtok(NULL, " \t");
  char *arg2 = strtok(NULL, " \t");
  char *arg3 = strtok(NULL, " \t"); // for optional extra args on some commands

  if (strcmp(cmd, "XMIN") == 0 && arg1) {
    X_MIN = parseUint(arg1); Serial.println("OK");
  } else if (strcmp(cmd, "XMAX") == 0 && arg1) {
    X_MAX = parseUint(arg1); Serial.println("OK");
  } else if (strcmp(cmd, "YMIN") == 0 && arg1) {
    Y_MIN = parseUint(arg1); Serial.println("OK");
  } else if (strcmp(cmd, "YMAX") == 0 && arg1) {
    Y_MAX = parseUint(arg1); Serial.println("OK");
  } else if (strcmp(cmd, "XSTEP") == 0 && arg1) {
    X_STEP = parseUint(arg1); if (X_STEP == 0) X_STEP = 1; Serial.println("OK");
  } else if (strcmp(cmd, "YSTEP") == 0 && arg1) {
    Y_STEP = parseUint(arg1); if (Y_STEP == 0) Y_STEP = 1; Serial.println("OK");
  } else if (strcmp(cmd, "DWELL") == 0 && arg1) {
    PIXEL_DWELL_TICKS = parseUint(arg1); Serial.println("OK");
  } else if (strcmp(cmd, "FRAME:PAUSE") == 0 && arg1) {
    FRAME_PAUSE_TICKS = parseUint(arg1); Serial.println("OK");
  } else if (strcmp(cmd, "XY") == 0 && arg1 && arg2) {
    uint32_t x = parseUint(arg1);
    uint32_t y = parseUint(arg2);
    setXYAndReport(x, y);
    Serial.println("OK");
  } else if (strcmp(cmd, "SCAN:ONCE") == 0) {
    abortFlag = false; lastHostActivity = millis();
    singleFrameRequest = true; Serial.println("OK");
  } else if (strcmp(cmd, "SCAN:CONT") == 0 && arg1) {
    abortFlag = false; lastHostActivity = millis();
    continuousScan = (strcmp(arg1, "ON") == 0 || strcmp(arg1, "1") == 0);
    Serial.println("OK");
  } else if (strcmp(cmd, "SCAN:DEBUG") == 0 && arg1) {
    abortFlag = false; lastHostActivity = millis();
    debugscan = (strcmp(arg1, "ON") == 0 || strcmp(arg1, "1") == 0);
    Serial.println("OK");
  } else if (strcmp(cmd, "SCAN:GLITCH") == 0) {
    abortFlag = false; lastHostActivity = millis();
    glitchScan = true;
    Serial.println("OK");
  } else if (strcmp(cmd, "SCAN:CENTER") == 0 && arg1) {
    abortFlag = false; lastHostActivity = millis();
    centerscan = (strcmp(arg1, "ON") == 0 || strcmp(arg1, "1") == 0);
    Serial.println("OK");
  } else if (strcmp(cmd, "STOP") == 0 || strcmp(cmd, "ABORT") == 0) {
    continuousScan = false;
    singleFrameRequest = false;
    rectScan = false;
    rectOnceRequest = false;
    abortFlag = true;
    laserArmed = false;

    // raster_scan_abort(&g_stepScan);   // ensure chunked scan is also stopped

    Serial.println("OK");
  } else if (strcmp(cmd, "CONF?") == 0) {
    printConfig();

 } else if (strcmp(cmd, "POWER?") == 0) {
    // printConfig();
    Serial.println(analogRead(TRANSMIT_SENSE_ADC_PIN));
    // Serial.println("OK");
    return;    

  } else if (strcmp(cmd, "INTEG:MODE") == 0 && arg1) {
    if (strcmp(arg1, "SUM") == 0 || strcmp(arg1, "0") == 0) {
      integrateMode = MODE_SUM; Serial.println("OK");
    } else if (strcmp(arg1, "MEAN") == 0 || strcmp(arg1, "1") == 0 || strcmp(arg1, "AVG") == 0) {
      integrateMode = MODE_MEAN; Serial.println("OK");
    } else {
      Serial.println("ERR");
    }
  } else if (strcmp(cmd, "INTEG:MODE?") == 0) {
    Serial.print("INTEG:MODE ");
    Serial.println(integrateMode == MODE_SUM ? "SUM" : "MEAN");

  // DARK:OFFSET <ch> <value>  — set per-channel dark offset (ADC counts, 0=disable)
  // DARK:OFFSET <value>       — set all channels to same offset
  // DARK:OFFSET?              — query offsets
  } else if (strcmp(cmd, "DARK:OFFSET") == 0 && arg1) {
    int v1 = atoi(arg1);
    if (arg2) {
      // two args: channel index + value
      int ch = v1;
      int val = atoi(arg2);
      if (ch >= 0 && ch < 3 && val >= 0 && val <= 4095) {
        darkOffset[ch] = (uint16_t)val;
        Serial.println("OK");
      } else { Serial.println("ERR"); }
    } else {
      // one arg: set all channels
      if (v1 >= 0 && v1 <= 4095) {
        darkOffset[0] = darkOffset[1] = darkOffset[2] = (uint16_t)v1;
        Serial.println("OK");
      } else { Serial.println("ERR"); }
    }
  } else if (strcmp(cmd, "DARK:OFFSET?") == 0) {
    Serial.print("DARK:OFFSET ");
    Serial.print(darkOffset[0]); Serial.print(" ");
    Serial.print(darkOffset[1]); Serial.print(" ");
    Serial.println(darkOffset[2]);

  // DARK:AUTO [n]  — park beam, average n ADC reads (default 64) per channel,
  //                  store as dark offsets, reply with measured values.
  //                  Safe to call with laser on — beam is parked outside optics.
  } else if (strcmp(cmd, "DARK:AUTO") == 0) {
    uint16_t n = arg1 ? (uint16_t)atoi(arg1) : 64;
    if (n < 1) n = 1; if (n > 1024) n = 1024;
    galvo->setXY(parkX, parkY);
    delayMicroseconds(500);  // settle
    uint32_t acc[3] = {0, 0, 0};
    for (uint16_t i = 0; i < n; i++) {
      acc[0] += analogRead(ADC_PINS[0]);
      acc[1] += analogRead(ADC_PINS[1]);
      acc[2] += analogRead(ADC_PINS[2]);
    }
    for (uint8_t c = 0; c < 3; c++) darkOffset[c] = (uint16_t)(acc[c] / n);
    Serial.print("DARK:OFFSET ");
    Serial.print(darkOffset[0]); Serial.print(" ");
    Serial.print(darkOffset[1]); Serial.print(" ");
    Serial.println(darkOffset[2]);

  // DARK:SAMPLE? [n]  — average n ADC reads (default 64) from all 3 channels
  // Returns: "DARK:SAMPLE <ch0_mean> <ch1_mean> <ch2_mean>"
  } else if (strcmp(cmd, "DARK:SAMPLE?") == 0) {
    uint16_t n = arg1 ? (uint16_t)atoi(arg1) : 64;
    if (n < 1) n = 1; if (n > 1024) n = 1024;
    uint32_t acc[3] = {0, 0, 0};
    for (uint16_t i = 0; i < n; i++) {
      acc[0] += analogRead(ADC_PINS[0]);
      acc[1] += analogRead(ADC_PINS[1]);
      acc[2] += analogRead(ADC_PINS[2]);
    }
    Serial.print("DARK:SAMPLE ");
    Serial.print(acc[0] / n); Serial.print(" ");
    Serial.print(acc[1] / n); Serial.print(" ");
    Serial.println(acc[2] / n);

  } else if (strcmp(cmd, "PARK:XY") == 0 && arg1 && arg2) {
    int px = atoi(arg1), py = atoi(arg2);
    if (px >= 0 && px <= 65535 && py >= 0 && py <= 65535) {
      parkX = (uint16_t)px; parkY = (uint16_t)py;
      Serial.println("OK");
    } else { Serial.println("ERR"); }
  } else if (strcmp(cmd, "PARK:XY?") == 0) {
    Serial.print("PARK:XY "); Serial.print(parkX); Serial.print(" "); Serial.println(parkY);
  } else if (strcmp(cmd, "PARK") == 0) {
    galvo->setXY(parkX, parkY);
    Serial.println("OK");
  } else if (strcmp(cmd, "LINE_SETTLE") == 0 && arg1) {
    int v = atoi(arg1);
    if (v >= 1 && v <= 128) { lineSettlePeriods = (uint8_t)v; Serial.println("OK"); }
    else Serial.println("ERR");
  } else if (strcmp(cmd, "LINE_SETTLE?") == 0) {
    Serial.print("LINE_SETTLE "); Serial.println(lineSettlePeriods);
  } else if (strcmp(cmd, "SCAN:CHAN") == 0 && arg1) {
    int v = atoi(arg1);
    if (v >= 1 && v <= 7) { scanChannelMask = (uint8_t)v; Serial.println("OK"); }
    else Serial.println("ERR");
  } else if (strcmp(cmd, "SCAN:CHAN?") == 0) {
    Serial.println(scanChannelMask);

  } else if (strcmp(cmd, "LASER:MODE") == 0 && arg1) {
    if (strcmp(arg1, "OFF") == 0 || strcmp(arg1, "0") == 0) {
      digitalWrite(ENABLE_LASER_PIN, LOW); 
      Serial.println("OK");
    } else if (strcmp(arg1, "ON") == 0 || strcmp(arg1, "1") == 0) {   
      if (laserArmed)    
        digitalWrite(ENABLE_LASER_PIN, HIGH); 
      Serial.println("OK");
    } else if (strcmp(arg1, "PULSE") == 0 && arg2) {
      laser_pulse(parseUint(arg2));
      Serial.println("OK");
    } else if (strcmp(arg1, "ARM") == 0) {
      laserArmed = true;
      Serial.println("OK");
    }else if (strcmp(arg1, "DISARM") == 0) {
      laserArmed = false;
      Serial.println("OK");
    }else {
      Serial.println("ERR");
    }
  } else if (strcmp(cmd, "LASER:MODE?") == 0) {
    Serial.print("LASER:MODE ");
    Serial.println(digitalRead(ENABLE_LASER_PIN));
  } else if (strcmp(cmd, "*IDN?") == 0) {
    Serial.println("Galvo Optics 1.0 (stable)");
    return;
  } else if (strcmp(cmd, "BENCH") == 0) {
    // Timing benchmark to diagnose scan speed.
    const uint32_t N = 10000;
    unsigned long t0, t1;

    // 1) raw adc_read (single channel already selected)
    adc_select_input(RETURN_SENSE_ADC_PIN - 26);
    t0 = micros();
    volatile uint32_t acc = 0;
    for (uint32_t i = 0; i < N; i++) acc += adc_read();
    t1 = micros();
    Serial.print("ADC_READ ns_per_call="); Serial.println((t1-t0) * 1000.0 / N);

    // 2) analogRead (Arduino wrapper)
    t0 = micros();
    for (uint32_t i = 0; i < N; i++) acc += analogRead(RETURN_SENSE_ADC_PIN);
    t1 = micros();
    Serial.print("ANALOG_READ ns_per_call="); Serial.println((t1-t0) * 1000.0 / N);

    // 3) galvo->tick() alone
    t0 = micros();
    for (uint32_t i = 0; i < N; i++) galvo->tick();
    t1 = micros();
    Serial.print("TICK ns_per_call="); Serial.println((t1-t0) * 1000.0 / N);

    // 4) setXY full call (writes + settle)
    t0 = micros();
    for (uint32_t i = 0; i < 100; i++) galvo->setXY(16000 + (i & 1), 16000);
    t1 = micros();
    Serial.print("SETXY us_per_call="); Serial.println((t1-t0) / 100.0);

    // 5) full per-pixel cycle (setXY + integrateDuringDwell(dwellTicks))
    t0 = micros();
    for (uint32_t i = 0; i < 100; i++) {
      galvo->setXY(16000 + (i & 1), 16000);
      integrateDuringDwell(PIXEL_DWELL_TICKS);
    }
    t1 = micros();
    Serial.print("PIXEL us_per_call="); Serial.print((t1-t0) / 100.0);
    Serial.print(" (dwell="); Serial.print(PIXEL_DWELL_TICKS); Serial.println(")");
    return;
  } else if (strcmp(cmd, "SCAN:RECT:ONCE") == 0) {
    rectOnceRequest = true; Serial.println("OK");
  } else if (strcmp(cmd, "SCAN:RECT") == 0 && arg1) {
    rectScan = (strcmp(arg1, "ON") == 0 || strcmp(arg1, "1") == 0);
    Serial.println("OK");
  }else if (strcmp(cmd, "MOD:WAVE") == 0 && arg1) {
    if (strcmp(arg1, "SINE") == 0) {
      MOD_WAVE = AD9833_SINE;
      mod_apply();
      Serial.println("OK");
    } else if (strcmp(arg1, "TRI") == 0 || strcmp(arg1, "TRIANGLE") == 0) {
      MOD_WAVE = AD9833_TRIANGLE;
      mod_apply();
      Serial.println("OK");
    } else if (strcmp(arg1, "SQUARE1") == 0 || strcmp(arg1, "SQ1") == 0) {
      MOD_WAVE = AD9833_SQUARE1;
      mod_apply();
      Serial.println("OK");
    } else if (strcmp(arg1, "SQUARE2") == 0 || strcmp(arg1, "SQ2") == 0) {
      MOD_WAVE = AD9833_SQUARE2;
      mod_apply();
      Serial.println("OK");
    } else {
      Serial.println("ERR");
    }
  } else if (strcmp(cmd, "MOD:WAVE?") == 0) {
    if (MOD_WAVE == AD9833_SINE) Serial.println("SINE");
    else if (MOD_WAVE == AD9833_TRIANGLE) Serial.println("TRIANGLE");
    else if (MOD_WAVE == AD9833_SQUARE1) Serial.println("SQUARE1");
    else if (MOD_WAVE == AD9833_SQUARE2) Serial.println("SQUARE2");
    else Serial.println("UNKNOWN");
  }else if (strcmp(cmd, "MOD:FREQ") == 0 && arg1) {
  MOD_FREQ_HZ = atof(arg1);
  mod_apply();
  Serial.println("OK");
} else if (strcmp(cmd, "MOD:FREQ?") == 0) {
  Serial.println(MOD_FREQ_HZ, 3);
} else if (strcmp(cmd, "MOD:ON") == 0) {
  MOD_ENABLED = true;
  mod_apply();
  Serial.println("OK");
} else if (strcmp(cmd, "MOD:OFF") == 0) {
  MOD_ENABLED = false;
  mod_apply();
  Serial.println("OK");
}  
   else {
    Serial.println("ERR");
  }
}


/*
 * Serial Command Reference
 * ========================
 * All commands are ASCII, newline-terminated. Replies are "OK", "ERR", or a value line.
 *
 * Scan geometry:
 *   XMIN <n>          Set left edge (DAC units, 0-65535)
 *   XMAX <n>          Set right edge
 *   YMIN <n>          Set bottom edge
 *   YMAX <n>          Set top edge
 *   XSTEP <n>         Pixels per DAC step in X
 *   YSTEP <n>         Pixels per DAC step in Y
 *   DWELL <n>         Dwell ticks per pixel
 *
 * Scan control:
 *   SCAN:ONCE         Capture one frame and stream it
 *   SCAN:CONT ON|OFF  Continuous scan mode
 *   SCAN:CENTER ON|OFF  Park beam at center (beam-align mode)
 *   SCAN:CHAN <mask>   ADC channel bitmask (1=A0, 2=A1, 4=A2, e.g. 3=A0+A1)
 *   LINE_SETTLE <n>   Dwell periods to wait (no sampling) at start of each scan line (1-64, default 1)
 *   LINE_SETTLE?      Query current line settle count
 *   ABORT             Stop any active scan
 *
 * -----------------------------------------------------------------------
 * BINARY FRAME PROTOCOL (SCAN:ONCE / SCAN:CONT)
 * -----------------------------------------------------------------------
 * All multi-byte integers are little-endian.
 *
 * Frame structure:
 *   [0xF0]           1 byte  — start-of-frame marker (HEADER_BYTE)
 *   [width]          2 bytes — uint16, pixels per row
 *   [height]         2 bytes — uint16, rows per frame
 *   [nChannels]      1 byte  — number of ADC channels (1–3)
 *   [row 0 data]     width × nChannels × 2 bytes — uint16 samples, interleaved by channel
 *   [row 1 data]     ...
 *   ...
 *   [row H-1 data]   ...
 *   [0xF1]           1 byte  — end-of-frame marker
 *
 * Row data layout (nChannels=3, width=W):
 *   [ch0_px0_lo][ch0_px0_hi][ch1_px0_lo][ch1_px0_hi][ch2_px0_lo][ch2_px0_hi]
 *   [ch0_px1_lo][ch0_px1_hi] ...
 *   i.e. channels are interleaved per pixel, not per row.
 *
 * CRITICAL: The 0xF1 end-of-frame marker MUST be consumed by the host
 * before starting the next scan. If it is left in the serial buffer it
 * will be read as the first byte of the next frame's row data, corrupting
 * the entire frame. The host must:
 *   1. After reading all rows, read and discard the 0xF1 byte.
 *   2. Before sending SCAN:ONCE, flush the input buffer (reset_input_buffer)
 *      to discard any 0xF1 from a previous aborted scan.
 *
 * Transmission: rows are flushed to serial at end-of-row (and mid-row if
 * the 512-byte TX buffer fills). The host must use a serial read timeout
 * long enough for the slowest row (pitch=1, max dwell: ~200ms per row at
 * 20µs dwell × 5001 pixels). At 2M baud, 10002 bytes/row takes ~40ms.
 * Recommended host serial timeout: 10 seconds.
 * -----------------------------------------------------------------------
 *
 * Integration:
 *   INTEG:MODE SUM|MEAN   Accumulation mode per pixel
 *                         SUM: boxcar sum (higher SNR at cost of range)
 *                         MEAN: boxcar mean (default, preserves ADC range)
 *   INTEG:MODE?           Query current mode
 *
 * Dark offset correction (baseline subtraction):
 *   DARK:AUTO [n]             Park beam, average n reads (default 64) per channel,
 *                               set offsets, reply "DARK:OFFSET ch0 ch1 ch2"
 *   DARK:OFFSET <val>         Set all channels to same offset (ADC counts)
 *   DARK:OFFSET <ch> <val>    Set one channel (ch=0,1,2)
 *   DARK:OFFSET?              Query offsets for all three channels
 *
 *   Each ADC sample has darkOffset[ch] subtracted before accumulation,
 *   clamped to zero. This maps the noise floor to zero and makes SUM mode
 *   useful. Capture a dark frame (beam parked) and push the mean ADC value
 *   as the offset. Persists until reset or explicitly cleared (DARK:OFFSET 0).
 *
 * Park position (beam safety):
 *   PARK                  Move galvos to park position immediately
 *   PARK:XY <x> <y>       Set park coordinates (default 0,0 = outside optics)
 *   PARK:XY?              Query current park position
 *
 *   The beam is automatically parked after every SCAN:ONCE frame.
 *   At 0,0 the beam cannot couple back through the objective — safe for
 *   biological samples and unattended operation.
 *
 * Modulation (lock-in):
 *   MOD:FREQ <hz>         DDS modulation frequency
 *   MOD:WAVE SINE|TRIANGLE|SQUARE1|SQUARE2
 *   MOD:ON / MOD:OFF      Enable/disable modulation
 *
 * Laser:
 *   LASER:MODE ON|OFF     Laser enable (firmware-side gate)
 *
 * Misc:
 *   IDN?                  Device identification string
 *   STATUS?               Print all current parameters
 *   SCAN:DEBUG ON|OFF     Verbose debug output
 */
void pollSerialCommands() {
  // Host disconnect watchdog disabled — was causing false aborts
  // TODO: re-enable with proper per-row activity tracking
  while (Serial.available() > 0) {
    lastHostActivity = millis();
    char c = Serial.read();

    if (c == '\r') continue;
    if (c == '\n') {
      if (cmdLen > 0) {
        cmdBuf[cmdLen] = '\0';
        handleCommand(cmdBuf);
        cmdLen = 0;
      }
    } else {
      if (cmdLen < sizeof(cmdBuf) - 1) {
        cmdBuf[cmdLen++] = c;
      }
    }
  }
}

// ----------------- Arduino setup/loop -----------------
void setup() {
  galvo = new XY2_100(default_pins);

  Serial.begin(2000000);
  lastHostActivity = millis();  // initialize watchdog so it doesn't fire immediately
  analogReadResolution(12);
  analogRead(RETURN_SENSE_ADC_PIN);  // settle ADC mux
  analogRead(TRANSMIT_SENSE_ADC_PIN);  // settle ADC mux
  // Explicitly init ADC GPIOs for direct adc_read() use in scan loop.
  // analogRead() does this internally but adc_read() does not.
  adc_gpio_init(26);  // A0
  adc_gpio_init(27);  // A1
  adc_gpio_init(28);  // A2
  
  pinMode(ENABLE_LASER_PIN,OUTPUT);
  uint32_t cx = (X_MIN + X_MAX) / 2;
  uint32_t cy = (Y_MIN + Y_MAX) / 2;
  galvo->setXY(cx, cy);

  init_modulator();

  Serial.println("READY");
  printConfig();
}

void loop() {
  pollSerialCommands();

  if (continuousScan || singleFrameRequest) {
    if (!debugscan) {
      rasterScanBinary(X_MIN, X_MAX, Y_MIN, Y_MAX, X_STEP, Y_STEP, PIXEL_DWELL_TICKS);
    } else {
      emitTestFrameForRasterParams(X_MIN, X_MAX, Y_MIN, Y_MAX, X_STEP, Y_STEP);
    }
    if (singleFrameRequest) singleFrameRequest = false;
    return;
  }else if (glitchScan){
    rasterScanGlitch(X_MIN, X_MAX, Y_MIN, Y_MAX, X_STEP, Y_STEP, PIXEL_DWELL_TICKS);
    glitchScan = false;
  }

  if (rectScan || rectOnceRequest) {
    scanRectanglePerimeter(X_MIN, X_MAX, Y_MIN, Y_MAX, X_STEP, Y_STEP, PIXEL_DWELL_TICKS);
    if (rectOnceRequest) rectOnceRequest = false;
    return;
  }

  if (centerscan) {
    pointScanCenter(X_MIN, X_MAX, Y_MIN, Y_MAX);
    return;
  }
}
