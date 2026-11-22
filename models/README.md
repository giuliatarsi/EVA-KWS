# Pretrained EVA candidates

These are the four trained candidates evaluated on the ESP32-S3. Each directory includes the complete inference network with trained weights in Keras, float32 TFLite and fully quantised int8 TFLite formats. `deployment.json` identifies the paired MFCC preprocessing, class order, source training run and activation threshold. `manifest.json` records file sizes and SHA-256 checksums.

| Candidate | Classes | MFCC / Mel | CNN filters | Kernel | Dropout |
|---|---|---|---|---|---|
| B001 | eva, non_target | 13 / 32 | 8–16–32 | 7 | 0.25 |
| B003 | eva, non_target | 13 / 32 | 8–16–32 | 3 | 0.25 |
| T001_dropout050 | eva, noise, unknown | 13 / 40 | 8–16–32 | 7 | 0.50 |
| T003_dropout025 | eva, noise, unknown | 20 / 40 | 8–16–32 | 3 | 0.25 |

All use 16 kHz audio, 1100 ms windows and FFT512. TFLite files contain the CNN, not microphone capture or MFCC extraction; the corresponding C++ front-end is in `firmware/libraries/EVA_MFCC`. The inference-only Keras files contain the network and weights, without the training optimizer state.

Arduino model arrays (`eva_int8_model.cpp` and available float32 arrays) are versioned beside their sketches. Recorded reference audio arrays (`reference_data.cpp`) remain excluded: sketches using boot self-tests still require those locally generated reference files. Generate matching references using the deployment tools; sharing weights does not include the dataset or experiment output directories.
