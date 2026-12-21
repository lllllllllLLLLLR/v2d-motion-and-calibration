# Video-to-Data — Motion Retargeting and Camera Calibration

For the **NVIDIA Video-to-Data Challenge · CoRL 2026**, I explored reconstruction on CPU, sensitivity to noise and motion retargeting. The notebooks document my experiments with the [official toolkit](https://github.com/nvidia-isaac/video_to_data).

[Inspect the distortion checks](calibration_audit.py) · [Project index](https://github.com/lllllllllLLLLLR/lllllllllLLLLLR#projects-by-research-area) · CoRL 2026 challenge · October 2026 GitHub archive

![Acceleration amplification before and after smoothing, with downstream motion diagnostics. The vertical reference marks a ratio of one.](docs/figures/motion-noise.png)

_Acceleration amplification before and after smoothing, with downstream motion diagnostics. The vertical reference marks a ratio of one._ [Notebook · cell 7](03_track2_noise_and_retarget.ipynb)

## What to check

The projection and inverse distortion steps use the same calibration. A small round-trip residual can survive a wrong focal length. Independent image points would test physical accuracy.

Run `python -m unittest -v test_cpu` before the full motion experiments. The audit uses only calibration metadata.

## Six-camera calibration audit

Run from the repository root with Python 3.10+ in a fresh environment.

```bash
python -m pip install numpy opencv-python-headless
python -m unittest -v test_cpu
python calibration_audit.py
```

The audit reads only [NVIDIA’s calibration JSON](https://huggingface.co/datasets/nvidia/video_to_data_challenge/blob/5f68335f3acc802033d1e80728c1633197521de8/track_3/public/meta/camera_calibration.json) into memory. For offline use pass `--file path/to/camera_calibration.json`. No GPU, videos, credentials or model weights are required.

For each of three ego and three external cameras the script checks focal lengths, principal point and matrix consistency. It projects 63 synthetic rays using the released lens coefficients, then inverts distortion. On the pinned snapshot the largest residual rounded to **0.000090 px** with OpenCV 4.8.1. The 0.1 px threshold checks numerical consistency on this grid. Physical calibration accuracy requires independent observed points. This test does not measure pose accuracy or camera synchronization.

## Larger experiments

Set `V2D_DATA_ROOT` to a mounted [dataset](https://huggingface.co/datasets/nvidia/video_to_data_challenge) directory containing `track_1`, `track_2` and `track_3` before starting Python. The CPU helpers and tracking scripts default to `./video_to_data_challenge`. Some archived notebook cells still use relative paths. For Colab or a GPU instance, mount data there and keep derived outputs under `outputs/`.

The CAD scripts additionally require prepared meshes and selected episodes. The cup search uses the first motion-capture pose for alignment. The depth experiment expects local weights and produces relative depth. The lightweight audit above runs independently of those research artifacts.

## What’s inside

- **Dataset audit** (`01_dataset_audit.ipynb`) — audits the V2D dataset: file inventory, formats, platform checks.
- **CPU reconstruction comparison** (`02_cpu_reconstruction_comparison.ipynb`) — compares reconstruction approaches under CPU constraints.
- **Track 2 noise & retarget** (`03_track2_noise_and_retarget.ipynb`) — noise robustness and retargeting analysis for robotic grounding.
- **Track 1 reconstruction** (`V2D_Track1_reconstruction.ipynb`) — monocular third-person video → 4D human-object interaction reconstruction.
- **CAD tracking experiments** — `v2_cad_tracking*.py` series (cup grabcut / cup search / dustpan / v2), CPU-based object tracking pipelines.
- **Report** — `V2D_Challenge_调研报告.md` (Chinese): challenge analysis from organizer / participant / judge perspectives.

## Layout

```
├── 01_dataset_audit.ipynb
├── 02_cpu_reconstruction_comparison.ipynb
├── 03_track2_noise_and_retarget.ipynb
├── V2D_Track1_reconstruction.ipynb
├── V2D_Challenge_调研报告.md
├── v2_cad_tracking*.py          # CAD object tracking experiments (CPU)
├── v2_cpu_experiments.py
├── v2_evaluate_cup_grabcut.py
├── v2_publish.py
└── v2d_cpu_utils.py
```

## Notes

- Depends on the official [video_to_data](https://github.com/nvidia-isaac/video_to_data) starter toolkit and dataset (not included).
- Heavy outputs, videos and rendered data are excluded (see `.gitignore`).
