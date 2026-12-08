# AI × Guzheng

This pilot compares lightweight linear classifiers for recognizing eight guzheng playing techniques across recording sources. It compares Mel, CQT, chroma, and fused feature thumbnails with a majority-class baseline.

Fused features correctly classified 66 of 257 test rows (25.7%). At the 0.50 confidence cutoff, it retained 28 of 257 predictions (10.9% coverage) and classified 19 of them correctly (67.9%). This is a small retained sample from isolated clips.

## Dataset and split audit

The [publisher’s dataset card](https://huggingface.co/datasets/ccmusic-database/GZ_IsoTech#statistics) lists 2,824 audio clips in the original/default corpus and 2,899 feature rows in the separate `eval` subset. The benchmark reads the three publisher-supplied Arrow shards, with no rows added or augmented by the benchmark. The publisher’s card does not map the 75-row difference back to individual original clips, so the counts below refer to feature rows.

| Split | Feature rows | Filename source prefixes |
| --- | ---: | --- |
| Training | 2,389 | `KONTAKT` (1,365), `yrs` (1,024) |
| Validation and calibration | 253 | `record` (74), `record4` (65), `record5` (114) |
| Test | 257 | `record` (76), `record4` (66), `record5` (115) |

Each split had unique feature filenames. Comparing all split pairs yielded zero shared filenames and zero identical stored image payloads by SHA-256 for each of Mel, CQT, and chroma. Training and test use distinct filename source-prefix groups. Validation and test share three groups, so the audit establishes exact feature separation and leaves related clips or shared recording sessions unresolved.

The local Arrow files matched the publisher’s SHA-256 checksums at the pinned revision.

| Local file | SHA-256 |
| --- | --- |
| `train.arrow` | `25cb923b33880d5a3b959604f9899721ecff1abf543fe44a1b7f8e396ce91448` |
| `validation.arrow` | `15a0f30d76222eefe240abe3a7f4c33ae6f3fbde8dda2cf3640210823378a3f4` |
| `test.arrow` | `8206e1ea068d114d3949fb4a4e3ae31f5d0c673335afefaa4d24760acf78b757` |

## Training and calibration

The linear classifiers use feature means and standard deviations from the training split. For each classifier, the script selects the checkpoint by validation macro-F1, then fits one temperature by minimizing negative log likelihood on validation logits. It divides test logits by that temperature before softmax. The 0.50 cutoff is one of four thresholds specified in the code. The script reports test metrics at each threshold and does not optimize the cutoff against test labels. The 0.50 result is a descriptive pilot result.

## Reproduce the pilot

1. Install NumPy, PyArrow, PyTorch, and Pillow in a Python environment.
2. Obtain `data-00000-of-00001.arrow` from each of `eval/train`, `eval/validation`, and `eval/test` in the [pinned evaluation release](https://huggingface.co/datasets/ccmusic-database/GZ_IsoTech/tree/9ff5a31a7f6b6285cc9c90411b8cbfc7a395c1ce/eval). Save the shards as `train.arrow`, `validation.arrow`, and `test.arrow` under `tmp/research-data/guzheng/`.
3. From the repository root, run `python research/ai-guzheng/run_mvp.py`. The script uses seed 2027 and writes [results.json](results.json), including per-class results, calibration, and accuracy versus coverage.

The source dataset remains available from its publisher.
