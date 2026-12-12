# Implementation and validation status

## Final version

`firmware/eva_bracelet_T001_dropout050/`: XIAO ESP32-S3 Sense, MFCC13/Mel40/FFT512 and INT8 T001 CNN. Threshold 0.51171875 requires EVA to exceed both negative scores. Audio capture runs separately; 1100 ms windows use a nominal 500 ms update interval.

Detection starts an eight-second pre-alert with 500 ms motor pulses. D2 cancels; otherwise BLE sends `SOS`. Recognition resumes with fresh audio. With no phone connected, events are logged locally but not queued for later delivery. Flutter/Firestore/Vercel/FCM handle phone location and contact notification requests.

## Recorded evidence

- Five-fold group-disjoint model comparison: selected EVA F1 95.91%.
- Three new live speakers: 48/50 target detections; 6/50 unintended pre-alerts on similar expressions; three unintended pre-alerts over a separate two-hour listening trial. These aggregate counts are manual annotations.
- 192 live windows: MFCC 570.750 ms, CNN 6.671 ms, total processing 579.346 ms; acquisition/serial output excluded. Processing exceeds the nominal update interval.
- Program storage 947,508 bytes; static RAM 206,640 bytes. Detailed serial memory reports are in the experimental archive.
- USB, smartphone connected via BLE: approximately 60 mA at 5.12 V (0.31 W) during listening; 120–130 mA during motor-on phases and an estimated 0.46–0.49 W averaged over the pulsed pre-alert. Displayed current returned to approximately 60 mA during alarm transmission. The tester displays current in 10 mA increments and may not resolve finer variations; these readings do not measure battery runtime.

Battery autonomy, notification delivery reliability/latency and background operation still need dedicated assessment. Diagnostic sketches and alternative models are retained separately; their settings/results must not be attributed to T001. [Paper](../paper/) · [Archive](../EVA_experimental_data_v1.zip).
