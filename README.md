# SpectralEarth: Training Hyperspectral Foundation Models at Scale

Nassim Ait Ali Braham, Conrad M. Albrecht, Julien Mairal, Jocelyn Chanussot, Yi Wang, Xiao Xiang Zhu

[IEEE JSTARS 2025](https://doi.org/10.1109/JSTARS.2025.3581451) · [arXiv](https://arxiv.org/abs/2408.08447) · [Dataset](https://geoservice.dlr.de/web/datasets/enmap_spectralearth) · [Models on Hugging Face](https://huggingface.co/aabnassim/spectral-earth)

![False-color composites of EnMAP patches from SpectralEarth](spectral_earth_dataset.png)

SpectralEarth contains 538,974 hyperspectral image patches from 11,636 EnMAP scenes.
We pretrain ResNet-50 and Vision Transformers on this dataset using MoCo-v2, DINO and MAE.

<a id="pretrained-model-card"></a>

## Pretrained models

Each backbone includes a [spectral adapter](src/backbones/spectral_adapter.py). Three 1D convolutions and average pooling map the 202 EnMAP bands to 128 features per pixel.

| Backbone       | Parameters |          MoCo-v2 |             DINO |                MAE |
| :------------- | ---------: | ---------------: | ---------------: | -----------------: |
| Spec. RN50     |      24.2M | [97 MB][rn-moco] | [97 MB][rn-dino] |                    |
| Spec. ViT-Tiny |       6.0M |                  |                  | [25 MB][spec-tiny] |
| Spec. ViT-S    |      22.5M |  [90 MB][s-moco] |  [90 MB][s-dino] |     [90 MB][s-mae] |
| Spec. ViT-B    |      87.5M |                  |                  |    [350 MB][b-mae] |
| Spec. ViT-L    |     305.5M |                  |                  |   [1.22 GB][l-mae] |
| Spec. ViT-H    |     633.7M |                  |                  |   [2.53 GB][h-mae] |

[rn-moco]: https://huggingface.co/aabnassim/spectral-earth/resolve/main/spec_rn50/moco.pth
[rn-dino]: https://huggingface.co/aabnassim/spectral-earth/resolve/main/spec_rn50/dino.pth
[spec-tiny]: https://huggingface.co/aabnassim/spectral-earth/resolve/main/spec_vit_tiny/mae.pth
[s-moco]: https://huggingface.co/aabnassim/spectral-earth/resolve/main/spec_vit_s/moco.pth
[s-dino]: https://huggingface.co/aabnassim/spectral-earth/resolve/main/spec_vit_s/dino.pth
[s-mae]: https://huggingface.co/aabnassim/spectral-earth/resolve/main/spec_vit_s/mae.pth
[b-mae]: https://huggingface.co/aabnassim/spectral-earth/resolve/main/spec_vit_b/mae.pth
[l-mae]: https://huggingface.co/aabnassim/spectral-earth/resolve/main/spec_vit_l/mae.pth
[h-mae]: https://huggingface.co/aabnassim/spectral-earth/resolve/main/spec_vit_h/mae.pth

## Feature extraction with Spec. ViT-S (MAE)

```bash
git clone https://github.com/AABNassim/spectral_earth.git
cd spectral_earth
pip install torch torchvision timm==1.0.14 numpy rasterio huggingface_hub
```

Run the example from the repository root. Replace `patch.tif` with the path to a SpectralEarth GeoTIFF.

```python
import numpy as np
import rasterio
import torch
from huggingface_hub import hf_hub_download

from src.backbones.spec_vit import SpecViTSmall
from src.transforms.normalize import NormalizeMeanStd

path = hf_hub_download(
    "aabnassim/spectral-earth", "spec_vit_s/mae.pth"
)
model = SpecViTSmall(num_classes=0)
model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
model.eval()

with rasterio.open("patch.tif") as src:
    image = torch.from_numpy(src.read(out_dtype="float32"))
assert image.shape == (202, 128, 128)

normalize = NormalizeMeanStd(
    mean=torch.from_numpy(np.load("data/statistics/mu.npy")),
    std=torch.from_numpy(np.load("data/statistics/sigma.npy")),
)

with torch.no_grad():
    x = normalize(image.unsqueeze(0))
    features, prefix = model.get_intermediate_layers(
        x, reshape=True, norm=True, return_prefix_tokens=True
    )[0]
    cls_token = prefix[:, 0]
```

For a 128 × 128 patch, `features` has shape `[1, 384, 32, 32]` and `cls_token` has shape `[1, 384]`.

## Dataset

[SpectralEarth](https://geoservice.dlr.de/web/datasets/enmap_spectralearth) covers 415,153 locations imaged between April 2022 and April 2024, including 73,307 with repeat acquisitions.
Each patch spans 128 × 128 pixels at 30 m resolution.

![Geographic distribution of the 11,636 EnMAP scenes in SpectralEarth](spectral_earth_map.png)

Following [HySpecNet-11k](https://hyspecnet.rsim.berlin/), we exclude bands 127–141 and 161–167 of the original 224-band EnMAP image (one-based) due to water vapor absorption.
The released patches already contain the remaining 202 bands. The [wavelength table](data/enmap_bands_remapped.csv) uses zero-based indices for SpectralEarth (`idx`) and EnMAP (`original_idx`).

## Downstream tasks

![EnMAP patches and reference labels for land cover, crop type and tree species](downstream_tasks_overview.png)

| Benchmark                                                  | Task                                  | Region        | Classes |
| :--------------------------------------------------------- | :------------------------------------ | :------------ | ------: |
| [EnMAP-CORINE](configs/experiment/downstream/corine)       | Multi-label land cover classification | Europe        |      19 |
| [EnMAP-CDL](configs/experiment/downstream/cdl)             | Crop type segmentation                | USA           |      14 |
| [EnMAP-NLCD](configs/experiment/downstream/nlcd)           | Land cover segmentation               | USA           |      15 |
| [EnMAP-TreeMap](configs/experiment/downstream/treemap)     | Tree species segmentation             | USA           |      24 |
| [EnMAP-BDForêt](configs/experiment/downstream/bdforet)     | Tree species segmentation             | France        |      12 |
| [EnMAP-EuroCrops](configs/experiment/downstream/eurocrops) | Crop type segmentation                | Europe        |      15 |
| [EnMAP-BNETD](configs/experiment/downstream/bnetd)         | Land cover segmentation               | Côte d’Ivoire |      10 |
| [DESIS-CDL](configs/experiment/downstream/desis_cdl)       | Crop type segmentation                | USA           |      14 |
| [EO-1-CDL](configs/experiment/downstream/eo1_cdl)          | Crop type segmentation                | USA           |      14 |

We use [Hyperview](configs/experiment/downstream/hyperview) for soil property regression (P₂O₅, K, Mg and pH) from airborne hyperspectral imagery.

[Dataset loaders](src/datasets) · [Train, validation and test splits](data/splits)

## Training

Install the training dependencies in the same environment.

```bash
pip install -r requirements.txt hydra-colorlog lightly wandb rich
```

Set `DATA_DIR` to the directory containing `enmap/` and the downstream datasets.
Both examples use [four GPUs](configs/trainer/ddp.yaml). Omit `~logger` to log runs to Weights & Biases.

### MAE pretraining

The [SpectralEarth loader](src/datasets/spectral_earth.py) groups acquisitions by location under `enmap/<location>/*.tif`.

```bash
python src/train.py --config-name pretrain \
    experiment=pretrain/mae/spec_vit_s \
    paths.data_dir="$DATA_DIR" '~logger'
```

### Crop type segmentation on EnMAP-CDL

The [CDL splits](data/splits/enmap_cdl) list paths relative to `enmap_cdl/enmap/` for images and `enmap_cdl/cdl/` for labels.

Set `WEIGHTS` to the path returned by `hf_hub_download` above. The default configuration freezes the backbone and trains the segmentation head.

```bash
python src/train.py --config-name downstream \
    experiment=downstream/cdl/spec_vit_s \
    paths.data_dir="$DATA_DIR" \
    protocol=frozen weight_init=mae \
    model.pretrained_weights="$WEIGHTS" '~logger'
```

For full fine-tuning, replace `protocol=frozen` with `protocol=finetune model.freeze_backbone=false`.

See the [MoCo-v2](configs/experiment/pretrain/moco), [DINO](configs/experiment/pretrain/dino) and [downstream](configs/experiment/downstream) configurations for other experiments.

## License

The code and pretrained models are released under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0).

The SpectralEarth dataset is distributed under the [EnMAP Data License](https://www.enmap.org/data/resources/EnMAP_Data_License.pdf). For the benchmark labels, we refer to the licenses of the original datasets.

## Citation

```bibtex
@article{aitalibraham2025spectralearth,
  title   = {{SpectralEarth}: Training Hyperspectral Foundation Models at Scale},
  author  = {Ait Ali Braham, Nassim and Albrecht, Conrad M. and Mairal, Julien and
             Chanussot, Jocelyn and Wang, Yi and Zhu, Xiao Xiang},
  journal = {IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing},
  year    = {2025},
  volume  = {18},
  pages   = {16780--16797},
  doi     = {10.1109/JSTARS.2025.3581451}
}
```

## Acknowledgements

We thank the EnMAP mission team for providing the data. The training code builds on [lightning-hydra-template](https://github.com/ashleve/lightning-hydra-template).
