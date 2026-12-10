# Hardware and development environment

XIAO ESP32-S3 Sense with PDM microphone CLK GPIO42 / DATA GPIO41. Mono PCM16 at 16 kHz, acquisition gain 2. SD CS GPIO21; ten-second recordings require FAT32 microSD and OPI PSRAM.

Adafruit 5648 driver: IN to D1 (GPIO2), V+ to 3V3_OUT, common GND; Adafruit 1201 vibration motor to OUT+/OUT-. Cancellation button connects D2 (GPIO3) to GND, with INPUT_PULLUP. See hardware/kicad for the wiring and optional battery. USB bench tests do not demonstrate battery autonomy. No capacitor is currently required by the bench-test wiring.

Arduino dependencies: Espressif esp32 core 3.3.12, Chirale_TensorFLowLite 2.0.0 and the repository EVA_MFCC library. Select XIAO_ESP32S3, USB CDC On Boot Enabled; serial monitor 115200 baud.
