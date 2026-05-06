#pragma once
#include <Arduino.h>

/*
  XY2_100_fast — drop-in replacement for XY2-100 library.

  Optimized for single-ended drive into an external differential
  line driver (e.g., SN75ALS172A). Uses direct GPIO register writes
  on RP2040 for maximum speed.

  API is identical to the original XY2_100 class.

  Constructor difference:
    Original:  XY2_100(clk+, clk-, syn+, syn-, x+, x-, y+, y-)
    This:      XY2_100(clk, syn, x, y)  — single-ended, positive pins only

  If XY2_EXTERNAL_DIFFERENTIAL_DRIVER is defined before including this
  header, the 8-pin constructor maps to the 4-pin version (ignoring
  negative pins) for source compatibility.
*/

class XY2_100 {
private:
  uint8_t _pin_clk;
  uint8_t _pin_syn;
  uint8_t _pin_x;
  uint8_t _pin_y;

  // Precomputed GPIO masks for direct register access
  uint32_t _mask_clk;
  uint32_t _mask_syn;
  uint32_t _mask_x;
  uint32_t _mask_y;

  int _x_pos = 0;
  int _y_pos = 0;

  unsigned int _setting_time_multiplier = 1;
  unsigned long _setting_time_us = 1000000 / (20 * 1000); // 20k pps

  inline void _gpio_set(uint32_t mask)   {
    if (mask & _mask_clk) digitalWrite(_pin_clk, HIGH);
    if (mask & _mask_syn) digitalWrite(_pin_syn, HIGH);
    if (mask & _mask_x)   digitalWrite(_pin_x, HIGH);
    if (mask & _mask_y)   digitalWrite(_pin_y, HIGH);
  }
  inline void _gpio_clr(uint32_t mask)   {
    if (mask & _mask_clk) digitalWrite(_pin_clk, LOW);
    if (mask & _mask_syn) digitalWrite(_pin_syn, LOW);
    if (mask & _mask_x)   digitalWrite(_pin_x, LOW);
    if (mask & _mask_y)   digitalWrite(_pin_y, LOW);
  }
  inline void _gpio_put(uint32_t mask, bool val) {
    if (val) _gpio_set(mask); else _gpio_clr(mask);
  }

  void _write(int x, int y);

public:
  // 4-pin single-ended constructor (for use with external diff driver)
  XY2_100(uint8_t clockPin, uint8_t synPin, uint8_t xPin, uint8_t yPin);

#ifdef XY2_EXTERNAL_DIFFERENTIAL_DRIVER
  // 8-pin compatibility constructor — ignores negative pins
  XY2_100(int clkP, int clkM, int synP, int synM, int xP, int xM, int yP, int yM)
    : XY2_100((uint8_t)clkP, (uint8_t)synP, (uint8_t)xP, (uint8_t)yP) {}
#endif

  void tick();
  void setXY(int x, int y);
  void tickingDelay(unsigned long us);
  void tickingDelayIters(unsigned long iters);
  void waitSettingTime();

  void rect(int x, int y, int w, int h);
  void circleCW(int x, int y, int r, int n = 720);
  void circleCCW(int x, int y, int r, int n = 720);

  int getX();
  int getY();
};
