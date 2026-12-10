# Arduino firmware

## Final bracelet

Open **`eva_bracelet_T001_dropout050/eva_bracelet_T001_dropout050.ino`**. This is the paper's final model: MFCC13/Mel40/FFT512, INT8 three-class CNN and threshold 0.51171875. `DEPLOYMENT.json` records its provenance. Pre-alert: eight seconds, 500 ms motor on/off; D2 cancels, otherwise BLE sends `SOS`. Audio captured during vibration is discarded before recognition resumes.

## Build

1. Install Espressif **esp32 3.3.12** and **Chirale_TensorFLowLite 2.0.0** in Arduino IDE.
2. Copy `libraries/EVA_MFCC` into your Arduino sketchbook's `libraries/` directory, preserving license notices.
3. Select **XIAO_ESP32S3**, USB CDC On Boot Enabled and the connected port. Serial monitor: **115200 baud**.
4. Model arrays are tracked, but `reference_data.cpp` contains recorded audio and is not. Recover the final export from the ZIP and copy its matching `arduino_reference/reference_data.cpp` to the sketch directory. For regenerated artifacts, replace matching model/reference headers and sources together; [deployment instructions](../deployment/README.md).

After boot, verify the reference self-test. Serial commands: `p` pause, `s` resume, `r` reference check, `m` memory/timing report, `b` reset timing statistics. The nominal 500 ms update interval is exceeded by approximately 579 ms of processing; audio capture continues in parallel.

## Other sketches

- `eva_dataset_recorder`: 10-second WAV recording; OPI PSRAM and FAT32 microSD required.
- `eva_bracelet_B001`, `eva_bracelet_B003`, `eva_bracelet_T003_dropout025`: alternative candidates with their own model configurations and validation-selected thresholds.
- `eva_bracelet`: binary B003 alias; `eva_bracelet_three_class`: T001 alias.
- `tests/`: saved-reference, continuous-recognition and motor diagnostics. Historical sketches retain their own preprocessing/model pairs.

Uploading a sketch replaces the board's running firmware. Boot parity validates a reference clip, not overall recognition reliability. [Wiring](../docs/hardware.md) · [Models](../models/README.md) · [Validation status](../docs/implementation.md).
