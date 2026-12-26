# Inference and evaluation

## Data

Use the [RSRD dataset and camera calibration](https://thu-rsxd.com/rsrd/) and the [RoadBEV frame lists and preprocessing](https://github.com/ztsrxh/RoadBEV). Commands run from the repository root. The example frame needs the two rectified `left_half` and `right_half` JPEGs, camera calibration and the test frame list with vehicle pose. Single-frame inference reads no LiDAR labels.

| Under the data root | Used for |
| --- | --- |
| `RSRD_calib/`, `filenames/{train,test}/` | Camera geometry and per-frame attitude |
| `RSRD-dense/train/<recording>/{left_half,right_half}/` | Stereo inputs for the paper split |
| `preprocessed/{train,test}/` | Released height grids and masks for training and paper-split scoring |
| `info_rsrd_dense/rsrd_dense_test/`, `RSRD-dense/test/{left_half,right_half,pcd}/` | Additional 296 frames and raw LiDAR references |

## Evaluate the checkpoint

```sh
python -m tools.benchmark --data data --checkpoint weights/rt-roadbev-61p5.pt --split paper --out outputs/paper
python -m tools.benchmark --data data --checkpoint weights/rt-roadbev-61p5.pt --split dense --out outputs/dense
```

These commands use PyTorch FP16. For the reported fused CUDA path, install CuPy 14 with a matching CUDA 12 toolkit and NVRTC (`python -m pip install "cupy-cuda12x[ctk]>=14,<15"`), then append `--fused-only`. Single-pair inference accepts `--fused`. Benchmark outputs include height arrays, a per-frame CSV and a JSON summary.

| Featured checkpoint · fused FP16 | Frames | MAE (cm) | RMSE (cm) | Cells with error > 0.5 cm |
| --- | ---: | ---: | ---: | ---: |
| [Paper split](../benchmarks/paper.csv) | 371 | 0.50271 | 0.60603 | 37.12% |
| [Additional timestamps](../benchmarks/dense.csv) | 296 | 0.60749 | 0.77466 | 42.04% |

Metrics are averaged per frame over LiDAR-valid cells with absolute reference height below 20 cm. The additional timestamps are disjoint from training and the paper test, and some drives recur. The benchmark used an RTX 4080, PyTorch 2.12.1+cu126, batch size one and synchronized forward passes after warm-up. The mean of 37.1 ms on the paper split excludes decoding, projection-index preparation and host transfers. The [FastRSR-stereo reference](https://arxiv.org/abs/2504.09535) reports 0.495 cm on the paper split.

## Custom rectified pairs

Supply images in the half-resolution RSRD geometry, at least 960 × 528. The loader takes the top-left 960 × 528 crop. Save `K` (3 × 3 rectified camera intrinsics in pixels), `R` (3 × 3 LiDAR-to-left-camera rotation) and `B` (stereo baseline in millimetres) in a NumPy NPZ file. Pass pitch, roll and yaw in degrees using the RSRD pose convention. Replace the example angles with the measured attitude for the frame.

```sh
python -m roadbev.infer --left left.jpg --right right.jpg --calib calibration.npz --pitch 0 --roll 0 --yaw 0 --out road.npy
```

## Pruning and training

The 2025 study introduces the compact road-elevation architecture. This release also includes a pruning and retraining extension. It structurally removes channels from the stereo encoder and retains the full road grid and 80 height bins. Training uses LiDAR supervision and distillation from the full RT-RoadBEV teacher. The recipe below requires the original full teacher state dictionary at `teacher.pt` (SHA-256 `17f643e757bdc7070de0c3f40def4ae8a95ce6201a5fc2be7707c26341ac76a9`). The released compact checkpoint runs independently.

```sh
python -m training.prepare --data data
python -m training.training_data
python -m training.train --out runs/pruned128
python -m training.train --start runs/pruned128/best.pt --width 48 --ratio 0.25 --epochs 3 --lr 0.000095 --out runs/pruned48
python -m roadbev.subpixel --data data
python -m training.refine_sampling --start runs/pruned48/best.pt --out runs/sampling48
```

Of the 1,210 original training frames, compact fine-tuning uses 1,088 and holds out two recording folders (122 frames) for model selection. The archived teacher had access to the full original training partition. The featured checkpoint uses the original projection and decoder with 200 steps of final-filter tuning. It reduced MAE from 0.50283 to 0.50271 cm on the paper split and from 0.60776 to 0.60749 cm on the additional frames. A separate validation-selected normalization experiment scored 0.54399 and 0.68763 cm on the two tests. The filter-only follow-up is the version shown in the [project viewer](https://ghimiredeepak.com.np/case-studies/rt-roadbev.html).

Checkpoint SHA-256: `6a392fd761c50d1715f190de7a8010234b731b85d1f41e75b41b88e6f5b0e085`.
