# Trained deployment candidates

**T001_dropout050 is the final paper model.** Each candidate includes inference-only Keras weights, float32/int8 TFLite and `deployment.json` with preprocessing, labels, source run and threshold. `manifest.json` records sizes and SHA-256 checksums.

| Candidate | Classes | MFCC/Mel | Kernel | Training dropout |
|---|---|---|---|---|
| B001 | eva, non_target | 13/32 | 7 | 0.25 |
| B003 | eva, non_target | 13/32 | 3 | 0.25 |
| **T001_dropout050** | eva, noise, unknown | 13/40 | 7 | 0.50 |
| T003_dropout025 | eva, noise, unknown | 20/40 | 3 | 0.25 |

All use 1D CNN filters 8–16–32, 16 kHz audio, 1100 ms windows and FFT512. TFLite contains the CNN, not microphone acquisition or MFCC extraction. T001's INT8 validation-selected threshold is 0.51171875.

Weight arrays are tracked beside the firmware sketches. Recorded-audio reference arrays remain ignored and are available through the final export in the [experimental archive](../EVA_experimental_data_v1.zip). [Deployment instructions](../deployment/README.md).
