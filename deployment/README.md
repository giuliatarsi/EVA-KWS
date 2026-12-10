# Model export and Arduino artifacts

The final paper model is **T001_dropout050**. `python -m training.train_final_three_class` trains it and exports Keras, float32 and int8 TFLite under `results/final_model_three_class/<run>/`. The binary `training.train_final` entry point exports B003 separately.

Curated trained weights are published in `models/`; the experimental ZIP also contains final-run configurations, manifests, predictions, threshold selection and Arduino reference artifacts. T001 uses MFCC13/Mel40/FFT512, input `[1,55,13]`, labels `eva, noise, unknown` and validation-selected threshold **0.51171875**. Calibration uses training features only; threshold/validation metrics are development results.

## Use the existing final export

Recover original paths with `python tools/unpack_experiments.py --destination output/recovered_v1`. The T001 run is `results/final_model_three_class/20261120_161757_451012/`. Its `arduino_reference/` contains the reference audio source required by the final sketch. Copy matching generated artifacts together; do not mix candidate references or preprocessing settings.

## Generate new Arduino artifacts

Open `deployment/prepare_arduino_reference.py`, set `RUN_FOLDER` to the intended completed export and optionally set `WAV_PATH`, then run F5 or `python -m deployment.prepare_arduino_reference`. The run and compatible audio must be available locally.

Copy generated model/reference `.h` and `.cpp` files to the target sketch. Weight arrays are versioned; recorded-audio `reference_data.cpp` remains ignored. The TFLite file contains the CNN only: firmware must use the matching MFCC front-end, quantisation parameters and class order. Preserve DSP licenses. [Firmware setup](../firmware/README.md).
