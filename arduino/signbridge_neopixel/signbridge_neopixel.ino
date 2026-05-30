/*
 * SignBridge — I2C NeoPixel status light (Arduino slave)
 *
 * The Raspberry Pi (I2C master) writes a single status byte to this Arduino,
 * which is an I2C slave at I2C_ADDRESS. The byte drives a NeoPixel:
 *     0 -> off
 *     1 -> green  (a phrase was created successfully)
 *     2 -> red    (phrase creation failed)
 *
 * Wiring (I2C):
 *   Pi SDA (GPIO2, pin 3) -> Arduino SDA (A4 on Uno/Nano, 20 on Mega)
 *   Pi SCL (GPIO3, pin 5) -> Arduino SCL (A5 on Uno/Nano, 21 on Mega)
 *   Pi GND                -> Arduino GND   (a common ground is REQUIRED)
 *   NeoPixel DIN -> NEOPIXEL_PIN via a ~330 ohm resistor; +5V and GND to strip.
 *
 * IMPORTANT: The Raspberry Pi's I2C lines are 3.3V, the Arduino's are 5V. Put a
 * bidirectional I2C level shifter between them, otherwise you can damage the
 * Pi's GPIO pins. Add a ~1000uF capacitor across the NeoPixel's 5V/GND.
 *
 * Library: install "Adafruit NeoPixel" via the Arduino Library Manager.
 */

#include <Wire.h>
#include <Adafruit_NeoPixel.h>

#define I2C_ADDRESS   0x08   // must match I2C_ADDRESS in status_light.py
#define NEOPIXEL_PIN  6
#define NUM_PIXELS    1

Adafruit_NeoPixel pixels(NUM_PIXELS, NEOPIXEL_PIN, NEO_GRB + NEO_KHZ800);

volatile uint8_t status = 0;     // last status byte received over I2C
volatile bool    dirty  = true;  // true when the pixel needs refreshing

// Called automatically (in interrupt context) whenever the Pi writes to us.
// Keep it tiny: just store the last byte and flag loop() to update the pixel.
void receiveEvent(int howMany) {
  while (Wire.available()) {
    status = Wire.read();
    dirty = true;
  }
}

void setColor(uint8_t r, uint8_t g, uint8_t b) {
  for (int i = 0; i < NUM_PIXELS; i++) {
    pixels.setPixelColor(i, pixels.Color(r, g, b));
  }
  pixels.show();
}

void setup() {
  pixels.begin();
  pixels.setBrightness(60);
  setColor(0, 0, 0);            // start off

  Wire.begin(I2C_ADDRESS);      // join the I2C bus as a slave
  Wire.onReceive(receiveEvent);
}

void loop() {
  if (dirty) {
    dirty = false;
    switch (status) {
      case 1:  setColor(0, 255, 0); break;  // green
      case 2:  setColor(255, 0, 0); break;  // red
      default: setColor(0, 0, 0);   break;  // off
    }
  }
}
