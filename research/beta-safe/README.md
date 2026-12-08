# BETA-Safe

This pilot examines how lighting, resolution, and occlusion affect single-camera pose estimates on climbing footage. It uses MoveNet SinglePose Lightning on 86 sampled frames from four videos in *The Way Up*.

The perturbations were a 65% brightness reduction, 4× spatial downsampling, and a synthetic body-centered occlusion. Mean normalized keypoint displacement from the model’s clean-frame predictions was 0.074, 0.177, and 0.247, respectively. Confidence had a weak negative correlation with stability under synthetic occlusion (r = −0.125). The clean-frame estimates serve as a repeatability reference. The pilot used no anatomical ground truth or climbing safety outcomes.

## Reproduce the pilot

1. Install NumPy and ONNX Runtime in a Python environment. Install FFmpeg and make `ffmpeg` and `ffprobe` available on your PATH.
2. Extract the four videos and their corresponding `_holdUsage.csv` annotations from [The Way Up dataset](https://zenodo.org/records/15196867). The helper queries the public ZIP without downloading the full archive.

   ```sh
   python research/beta-safe/remote_zip.py extract p1/green.mp4 p3/orange.mp4 p6/green.mp4 p8/orange.mp4 p1/green_holdUsage.csv p3/orange_holdUsage.csv p6/green_holdUsage.csv p8/orange_holdUsage.csv
   ```

3. Place the [MoveNet SinglePose Lightning](https://github.com/PINTO0309/PINTO_model_zoo/tree/main/115_MoveNet) 192×192 float32 ONNX model at `tmp/research-data/beta-safe/movenet-singlepose-lightning.onnx`.
4. From the repository root, run `python research/beta-safe/run_mvp.py`. The script writes [results.json](results.json), including displacement, confidence, and coverage at different thresholds.

The videos, annotations, and model remain available from their publishers.
