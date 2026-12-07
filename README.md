# GDEE for cephalometric landmark detection

GDEE locates anatomical landmarks in lateral cephalograms. For each landmark, the detector proposes several moves on a shared image feature map, scores each position with local image evidence, and merges nearby candidates. After six rounds, a weighted average of the surviving positions gives the predicted coordinate.

[![GDEE architecture](figures/architecture-preview.png)](figures/architecture.pdf)

## Search trajectory

Six successive candidate configurations on one held-out cephalogram illustrate how the search behaves in this example. Select any panel to open the original PDF.

| Frame 1 | Frame 2 | Frame 3 |
| :---: | :---: | :---: |
| [![Frame 1](figures/fig_video_case01_step01.png)](figures/fig_video_case01_step01.pdf) | [![Frame 2](figures/fig_video_case01_step02.png)](figures/fig_video_case01_step02.pdf) | [![Frame 3](figures/fig_video_case01_step03.png)](figures/fig_video_case01_step03.pdf) |
| **Frame 4** | **Frame 5** | **Frame 6** |
| [![Frame 4](figures/fig_video_case01_step04.png)](figures/fig_video_case01_step04.pdf) | [![Frame 5](figures/fig_video_case01_step05.png)](figures/fig_video_case01_step05.pdf) | [![Frame 6](figures/fig_video_case01_step06.png)](figures/fig_video_case01_step06.pdf) |

## Reported results

| Test set | Landmarks | MRE (mm) | SDR within 2 mm |
| --- | ---: | ---: | ---: |
| Aariz | 29 | 1.189 | 85.13% |
| External PKU | 19 | 1.171 | 87.17% |

The external PKU result uses the frozen Aariz checkpoint and scores the 19 matched landmarks. The different landmark sets limit direct comparison between the two test errors. MRE is mean radial error and SDR is success detection rate. The [metrics directory](metrics/) contains the four manuscript tables as CSVs.

## Run the code

Use Python 3.11 and a CUDA-capable GPU for training. The reference environment used PyTorch 2.5.1 and TorchVision 0.20.1 with CUDA 12.1. Obtain [Aariz from its dataset authors](https://github.com/manwaarkhd/aariz) and retain the official 700/150/150 splits, both annotators' files and the per-image pixel-spacing CSV. The consensus target is the coordinate-wise mean of both sets of annotations.

~~~sh
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
~~~

Download [the trained Aariz checkpoint](https://github.com/rafaelagarciaramirez/gdee-cephalometric-landmarks/releases/download/v0.1.0/gdee-aariz29.pt) into the weights directory. The [checksum file](weights/SHA256SUMS) records its SHA-256. This command scores the checkpoint on Aariz validation and test.

~~~sh
python train.py --data-root /path/to/Aariz \
  --evaluate-weights weights/gdee-aariz29.pt --output-dir runs/aariz-eval
~~~

To train from the reference ImageNet initialization, obtain [the matching ResNet-50 weights](https://download.pytorch.org/models/resnet50-11ad3fa6.pth) and run:

~~~sh
python train.py --data-root /path/to/Aariz \
  --backbone-weights /path/to/resnet50-11ad3fa6.pth --output-dir runs/aariz-train
~~~

Choose a new output directory for each run. Set --pixel-spacing-csv if the official CSV is stored outside the dataset root. Training uses seed 42 and selects the checkpoint by validation MRE. Outputs include weights, training history, and aggregate and per-landmark metrics. Fresh training can vary across hardware and software builds. The CLI evaluates Aariz. The external PKU results are included in the reference tables.

## License

The source code is distributed under the [MIT License](LICENSE). Dataset access and reuse are governed by the original dataset providers.
