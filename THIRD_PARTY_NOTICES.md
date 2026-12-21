# Third-party notices

## MIT License

- The training code in `src/train.py` and `src/utils/` is adapted from [lightning-hydra-template](https://github.com/ashleve/lightning-hydra-template#license). Copyright (c) 2021 ashleve.
- The dataset loader in `src/datasets/enmap_cdl_nlcd.py` is adapted from [TorchGeo](https://github.com/torchgeo/torchgeo/blob/v0.5.0/torchgeo/datasets/ssl4eo_benchmark.py). Copyright (c) Microsoft Corporation. All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## Apache License 2.0

The intermediate layer methods in `src/backbones/spec_vit.py` are adapted from [timm](https://github.com/huggingface/pytorch-image-models/blob/v0.9.16/timm/models/vision_transformer.py#L631-L678), licensed under the [Apache License 2.0](LICENSE).
SpectralEarth applies the spectral adapter before patch embedding and extracts features from the wrapped Vision Transformer.

Copyright 2020, Ross Wightman
