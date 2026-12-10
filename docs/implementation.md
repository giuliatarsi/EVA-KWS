# Implementation and validation status

## Final version

`firmware/eva_bracelet_T001_dropout050/`: XIAO ESP32-S3 Sense, MFCC13/Mel40/FFT512 and INT8 T001 CNN. Threshold 0.51171875 requires EVA to exceed both negative scores. Audio capture runs separately; 1100 ms windows use a nominal 500 ms update interval.

Detection starts an eight-second pre-alert with 500 ms motor pulses. D2 cancels; otherwise BLE sends `SOS`. Recognition resumes with fresh audio. With no phone connected, events are logged locally but not queued for later delivery. Flutter/Firestore/Vercel/FCM handle phone location and contact notification requests.

## Recorded evidence

- Five-fold group-disjoint model comparison: selected EVA F1 95.91%.
- Three new live speakers: 48/50 target detections; 6/50 unintended pre-alerts on similar expressions; three unintended pre-alerts over a separate two-hour listening trial. These aggregate counts are manual annotations.
- 192 live windows: MFCC 570.750 ms, CNN 6.671 ms, total processing 579.346 ms; acquisition/serial output excluded. Processing exceeds the nominal update interval.
- Program storage 947,508 bytes; static RAM 206,640 bytes. Detailed serial memory reports are in the experimental archive.
- USB, no phone connected: approximately 0.31 W listening; estimated 0.46–0.49 W during pulsed pre-alert. These are indicative display-based measurements, not battery-runtime or instantaneous-peak measurements.

Battery autonomy, notification delivery reliability/latency and background operation still need dedicated assessment. Diagnostic sketches and alternative models are retained separately; their settings/results must not be attributed to T001. [Paper](../paper/) · [Archive](../EVA_experimental_data_v1.zip).
