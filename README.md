# RT-RoadBEV

Estimate road elevation from a rectified stereo pair and vehicle attitude. The model returns a **164 × 64 grid** in centimetres, with one cell per 3 cm of road and a forward range of 2.16–7.08 m.

[Paper](https://arxiv.org/abs/2504.18112) · [Interactive results](https://ghimiredeepak.com.np/case-studies/rt-roadbev.html) · [Download the pruned checkpoint](https://github.com/ghimiredhikura/RT-RoadBEV/releases/download/v1.0.0/rt-roadbev-61p5.pt)

| Model | Parameters | MAE · 371 pairs | MAE · 296 additional pairs |
| --- | ---: | ---: | ---: |
| RT-RoadBEV | 6,673,346 | 0.4969 cm | 0.5465 cm |
| **61.5% pruned, fine-tuned** | **2,566,466** | **0.5027 cm** | **0.6075 cm** |

The compact model takes **37.1 ms per stereo pair** on an RTX 4080 with FP16 and fused projection. This measures GPU inference. The additional test uses reference heights reconstructed from raw LiDAR. [Benchmark protocol and per-frame scores](docs/experiments.md)

## Run

Use an NVIDIA GPU and a CUDA-enabled [PyTorch and torchvision installation](https://pytorch.org/get-started/locally/). The checkpoint is included in the clone. With the [RSRD images, calibration and RoadBEV frame lists](docs/experiments.md#data) under `data/`, run:

```sh
git clone https://github.com/ghimiredhikura/RT-RoadBEV.git
cd RT-RoadBEV
python -m pip install -r requirements.txt
python -m roadbev.infer --data data --frame 20230408023811.400 --out road.npy
```

The first row of `road.npy` is farthest from the camera. Positive values indicate road above the reference plane. [Custom stereo pairs, evaluation and training](docs/experiments.md)

## Paper

Deepak Ghimire, Byoungjun Kim, Donghoon Kim and SungHwan Jeong. *Study on Real-Time Road Surface Reconstruction Using Stereo Vision*. IICC, 2025. [arXiv:2504.18112](https://arxiv.org/abs/2504.18112)

The stereo architecture and data loader build on [RoadBEV](https://github.com/ztsrxh/RoadBEV). The upstream MIT notice is preserved in [LICENSE](LICENSE).
