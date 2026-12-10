# Dataset V3

1701 clips: **576 eva**, **690 unknown**, **435 noise**; 26 speaker IDs and 10 environment IDs. Recorded with the Sense microphone, labelled/segmented using Edge Impulse. WAV format: PCM16 mono, 16 kHz, 1100 ms.

```text
data_v3/
  training/{eva,unknown,noise}/...wav
  test/{eva,unknown,noise}/...wav
```

Optional `validation/` and `test_finale/` use the same class directories. Filenames preserve `Pxx` speaker or `Axx` environment IDs. Keep all recordings/segments of a group together; duplicate audio or group overlap across original subsets is rejected.

`eva` contains the complete “EVA aiutami” phrase. `unknown` includes other speech, isolated phrase components and confusing expressions; `noise` contains non-speech sounds. Binary experiments merge unknown/noise into 1125 negatives in memory.

Grouped cross-validation pools historical training/test data. Final export uses a grouped training/validation split and excludes `test_finale` if present. Model-selection and threshold-calibration data are not an untouched final test.

Data are published in the [experimental ZIP](../EVA_experimental_data_v1.zip), not as ordinary WAV files. Recover them using `python tools/unpack_experiments.py --destination output/recovered_v1`, then copy `output/recovered_v1/data_v3/` to the repository root. New versions should preserve group IDs and matched evaluation protocols.
