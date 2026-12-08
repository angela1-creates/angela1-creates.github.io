# AI × Guzheng

This pilot compares lightweight linear classifiers for recognizing eight guzheng playing techniques across recording sources. It compares Mel, CQT, chroma, and fused feature thumbnails with a majority-class baseline.

Training used 2,389 samples from sampler-library and isolated performer sources. Calibration used 253 real-recording samples. The source-held-out test split contained 257 samples. Fused features achieved 25.7% accuracy across the test split. At a calibrated confidence cutoff of 0.50, accuracy was 67.9% among 28 retained predictions, with 10.9% coverage. The small retained sample and focus on isolated techniques limit what the pilot can establish about full performances.

## Reproduce the pilot

1. Install NumPy, PyArrow, PyTorch, and Pillow in a Python environment.
2. Obtain the feature Arrow files from the [CCMusic GZ_IsoTech evaluation release](https://huggingface.co/datasets/ccmusic-database/GZ_IsoTech). Place the supplied training, validation, and test splits at `tmp/research-data/guzheng/train.arrow`, `validation.arrow`, and `test.arrow` within that same directory.
3. From the repository root, run `python research/ai-guzheng/run_mvp.py`. The script uses seed 2027 and writes [results.json](results.json), including per-class results, calibration, and accuracy versus coverage.

The source dataset remains available from its publisher.
