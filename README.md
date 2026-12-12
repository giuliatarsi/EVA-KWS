# EVA — Emergency Voice Activated Bracelet

Digital Systems Design project, Politecnico di Milano. EVA recognises the Italian phrase **“EVA aiutami”** on a XIAO ESP32-S3 Sense. It starts an **eight-second vibration pre-alert**, cancellable by button; otherwise it sends `SOS` over BLE to a smartphone. The Flutter app retrieves phone location and requests contact push notifications through the backend. Recognition is local; remote delivery requires the phone, permissions and Internet access.

## Final prototype

**T001_dropout050**: three-class 1D CNN, filters 8–16–32, kernel 7, training dropout 0.50; MFCC13 / Mel40 / FFT512. Audio: 16 kHz, 1100 ms windows, nominal 500 ms updates. INT8 threshold: **0.51171875**, selected on validation predictions. Processing takes about 579 ms, exceeding the nominal interval.

Mean EVA F1 is **95.91%** across five group-disjoint folds. Live trials detected 48/50 target utterances, with 6/50 unintended pre-alerts on similar expressions and three unintended pre-alerts during two hours of listening. These are prototype results, not evidence of emergency-use reliability or battery autonomy.

## Contents

| Directory | Contents |
|---|---|
| `training/` | MFCC extraction, CNN comparison, cross-validation and final training |
| `deployment/` | TFLite conversion and Arduino reference generation |
| `models/` | Trained deployment candidates and exact configuration metadata |
| `firmware/` | Final bracelet, comparison sketches, recorder and MFCC library |
| `eva_gateway/` | Flutter app and Vercel/Firebase notification backend |
| `hardware/kicad/` | Wiring/design files |
| `paper/` | Paper source and figures |
| `docs/` | Dataset, hardware and validation notes |
| `tools/` | Experimental archive recovery utility |

## Getting started

```sh
git lfs install
git clone https://github.com/giuliatarsi/EVA-KWS.git
cd EVA-KWS
git lfs pull
```

- **Data/results:** download [EVA_experimental_data_v1.zip](EVA_experimental_data_v1.zip), read its README and verify with `shasum -a 256 -c EVA_experimental_data_v1.zip.sha256`. The archive contains exact-duplicate mappings; use `python tools/unpack_experiments.py --destination output/recovered_v1` to reconstruct original paths. Copy recovered `data_v3/` to the repository root before training. Do not commit the extracted tree.
- **Python:** use a compatible TensorFlow environment; `requirements.txt` lists dependencies. In a new environment: `python -m pip install -r requirements.txt`. See [training](training/README.md).
- **Bracelet:** use `firmware/eva_bracelet_T001_dropout050/`. See [Arduino setup](firmware/README.md) and [hardware](docs/hardware.md).
- **App/backend:** see [gateway setup](eva_gateway/README.md).
- **Paper:** [read the PDF](paper/conference_101719.pdf) or see [LaTeX instructions](paper/README.md).

The archive is a versioned experimental snapshot. Normal local datasets, caches and results remain ignored; curated models and the LFS archive are published. Retain the bundled DSP source/license notices. `code_app.dart` is a historical Telegram prototype; the current app is `eva_gateway/lib/main.dart`.
