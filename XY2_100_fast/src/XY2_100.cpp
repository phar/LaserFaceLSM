#include "XY2_100.h"
#include <hardware/gpio.h>

/*
  XY2_100_fast — direct GPIO register implementation.

  Key optimizations over original:
  1. Single pin per signal (external diff driver handles +/-)
  2. Direct SIO register writes instead of digitalWrite()
  3. Clock + data set in minimal instructions
  4. No DifferentialWirePair object overhead
*/

XY2_100::XY2_100(uint8_t clockPin, uint8_t synPin, uint8_t xPin, uint8_t yPin) {
  _pin_clk = clockPin;
  _pin_syn = synPin;
  _pin_x   = xPin;
  _pin_y   = yPin;

  _mask_clk = 1u << clockPin;
  _mask_syn = 1u << synPin;
  _mask_x   = 1u << xPin;
  _mask_y   = 1u << yPin;

  _setting_time_us *= _setting_time_multiplier;

  pinMode(clockPin, OUTPUT);
  pinMode(synPin, OUTPUT);
  pinMode(xPin, OUTPUT);
  pinMode(yPin, OUTPUT);

  _gpio_clr(_mask_clk | _mask_syn | _mask_x | _mask_y);
}

void XY2_100::tick() {
  _gpio_set(_mask_clk);
  _gpio_clr(_mask_clk);
}

void XY2_100::tickingDelay(unsigned long us) {
  unsigned long start = micros();
  while (micros() - start < us) {
    tick();
  }
}

void XY2_100::waitSettingTime() {
  tickingDelay(_setting_time_us);
}

void XY2_100::_write(int x, int y) {
  // All data is latched on falling edge of clock.
  // We set data + clock high simultaneously, then drop clock.

  // Begin frame: sync high, clock high
  _gpio_set(_mask_clk | _mask_syn);

  // Header: [0, 0, 1] for both X and Y
  // Bit 0: X=0, Y=0
  _gpio_clr(_mask_x | _mask_y);
  _gpio_clr(_mask_clk);
  _gpio_set(_mask_clk);

  // Bit 1: X=0, Y=0 (already clear)
  _gpio_clr(_mask_clk);
  _gpio_set(_mask_clk);

  // Bit 2: X=1, Y=1
  _gpio_set(_mask_x | _mask_y);
  _gpio_clr(_mask_clk);
  _gpio_set(_mask_clk);

  // 16 data bits, MSB first
  uint8_t parity_x = 0;
  uint8_t parity_y = 0;

  for (int i = 15; i >= 0; i--) {
    uint8_t bx = (x >> i) & 1;
    uint8_t by = (y >> i) & 1;

    // Build set/clear masks for X and Y simultaneously
    uint32_t set_mask = 0;
    uint32_t clr_mask = 0;

    if (bx) set_mask |= _mask_x; else clr_mask |= _mask_x;
    if (by) set_mask |= _mask_y; else clr_mask |= _mask_y;

    // Apply data
    if (clr_mask) _gpio_clr(clr_mask);
    if (set_mask) _gpio_set(set_mask);

    // Clock falling edge (data latched here)
    _gpio_clr(_mask_clk);
    _gpio_set(_mask_clk);

    parity_x ^= bx;
    parity_y ^= by;
  }

  // Parity bit
  {
    uint32_t set_mask = 0;
    uint32_t clr_mask = 0;
    if (parity_x) set_mask |= _mask_x; else clr_mask |= _mask_x;
    if (parity_y) set_mask |= _mask_y; else clr_mask |= _mask_y;
    if (clr_mask) _gpio_clr(clr_mask);
    if (set_mask) _gpio_set(set_mask);
    _gpio_clr(_mask_clk);
    _gpio_set(_mask_clk);
  }

  // End frame: sync low
  _gpio_clr(_mask_syn);
}

void XY2_100::setXY(int x, int y) {
  _write(x, y);
  _x_pos = x;
  _y_pos = y;
  waitSettingTime();
}

void XY2_100::rect(int x, int y, int w, int h) {
  for (int i = 0; i < w; i++) setXY(x + i, y);
  for (int i = 0; i < h; i++) setXY(x + w, y + i);
  for (int i = 0; i < w; i++) setXY(x + w - i, y + h);
  for (int i = 0; i < h; i++) setXY(x, y + h - i);
}

void XY2_100::circleCW(int x, int y, int r, int n) {
  for (int i = 0; i < n; i++)
    setXY(x + r * cos(2 * PI * i / n), y + r * sin(2 * PI * i / n));
}

void XY2_100::circleCCW(int x, int y, int r, int n) {
  for (int i = n; i >= 0; i--)
    setXY(x + r * cos(2 * PI * i / n), y + r * sin(2 * PI * i / n));
}

int XY2_100::getX() { return _x_pos; }
int XY2_100::getY() { return _y_pos; }
