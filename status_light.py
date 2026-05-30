"""Drive an Arduino NeoPixel status light from the Raspberry Pi over I2C.

The Raspberry Pi is the I2C *master*; the Arduino is a *slave* listening at
`I2C_ADDRESS`. We write a single status byte to it:

    OFF   (0) -> turn the LED off
    GREEN (1) -> a phrase was created successfully
    RED   (2) -> phrase creation failed

If the I2C hardware or the `smbus2` library isn't available (e.g. running on a
laptop during development), every call degrades to a harmless no-op so the rest
of the app keeps working. Install the dependency on the Pi with:

    pip install smbus2
"""

I2C_BUS = 1            # /dev/i2c-1 — the user-facing I2C bus on the Raspberry Pi
I2C_ADDRESS = 0x08     # must match the address in the Arduino sketch

OFF, GREEN, RED = 0, 1, 2

try:
    from smbus2 import SMBus
except ImportError:
    SMBus = None


class StatusLight:
    """Thin wrapper around an I2C write to the Arduino NeoPixel controller."""

    def __init__(self, bus=I2C_BUS, address=I2C_ADDRESS):
        self.address = address
        self._bus = None
        if SMBus is None:
            print('[status_light] smbus2 not installed; LED signalling disabled')
            return
        try:
            self._bus = SMBus(bus)
        except (FileNotFoundError, OSError) as exc:
            # No /dev/i2c-N (not a Pi, or I2C not enabled via raspi-config).
            print(f'[status_light] I2C bus {bus} unavailable ({exc}); '
                  'LED signalling disabled')

    @property
    def connected(self):
        return self._bus is not None

    def _send(self, value):
        if self._bus is None:
            return
        try:
            self._bus.write_byte(self.address, value)
        except OSError as exc:
            # Arduino unplugged / not acknowledging — don't crash the app.
            print(f'[status_light] I2C write failed ({exc})')

    def success(self):
        """Phrase created successfully -> green."""
        self._send(GREEN)

    def failure(self):
        """Phrase creation failed -> red."""
        self._send(RED)

    def off(self):
        """Clear the light -> off."""
        self._send(OFF)

    def close(self):
        if self._bus is not None:
            try:
                self.off()
                self._bus.close()
            except OSError:
                pass
            self._bus = None
