# Third-Party Notices

Original CoSAE contributions are covered by the root [MIT license](LICENSE).
The adapted portions listed below retain their upstream licenses. The
dev package therefore declares `MIT AND Apache-2.0 AND BSD-2-Clause-Views`,
not MIT alone. Dependencies,
downloaded model code, checkpoints and datasets have their own terms and are
not relicensed by this repository.

## Adapted Code

| Local file | Source | License and changes |
| --- | --- | --- |
| `src/spatial_sae/training/sae_training.py` | [dictionary_learning](https://github.com/saprmarks/dictionary_learning), `dictionary_learning/training.py` | MIT, notice below. Adapted for cached patch features, spatial objectives and project logging. |
| `src/spatial_sae/evaluation/c2/metric.py` | [FaCT](https://github.com/m-parchami/FaCT), `fact/analysis/dino_consistency.py` | Apache-2.0. Adapted for native SAE patch maps, explicit input checks and algebraically equivalent pairwise aggregation. |
| `scripts/evaluation/sae_overlap/evaluate_seed_overlap.py` | [sae_overlap](https://github.com/SrGonao/sae_overlap/tree/b843900e7c1deaf9c3e0acc84f1f8df7d9266bd7) | Apache-2.0. Adapted Hungarian decoder matching to the project's checkpoints and outputs. |
| `src/spatial_sae/evaluation/segmentation/linear_probe.py`, boundary helpers | [Boundary IoU API](https://github.com/bowenc0221/boundary-iou-api), `boundary_iou/utils/boundary_utils.py` | BSD-2-Clause-Views, notice below. Adapted the boundary-band calculation to binary arrays and semantic-mask evaluation. |

The full Apache-2.0 license is retained in
[LICENSE.upstream](scripts/evaluation/sae_overlap/LICENSE.upstream).
Source files also identify the upstream implementations.

## dictionary_learning MIT Notice

Copyright (c) 2024 saprmarks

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

## Boundary IoU API Notice

Copyright (c) 2021, Bowen Cheng
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR
ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

The views and conclusions contained in the software and documentation are those
of the authors and should not be interpreted as representing official policies,
either expressed or implied, of the FreeBSD Project.
