# Third-party notices

## ACT

The policy architecture and selected utilities derive from ACT (Action Chunking with Transformers), Copyright (c) 2023 Tony Z. Zhao, distributed under the MIT license.

- Upstream: https://github.com/tonyzhaozh/act
- License: `../LICENSE` and `ACT-LICENSE.txt`

The RelAct modules and release reorganization retain the repository's existing MIT licensing context. This notice does not assert authorship of upstream ACT code.

## DETR

The minimal modules under `detr/` derive from facebookresearch/detr and retain the original Facebook copyright headers. DETR is distributed under Apache License 2.0.

- Upstream: https://github.com/facebookresearch/detr
- License: `DETR-LICENSE.txt`

Unused DETR utilities and training/detection models were removed; package imports were adjusted for this repository.

## SAM 2

SAM 2 is an external dependency and is not vendored here. Obtain source and checkpoints from the official repository and follow its license and checkpoint terms.

- Upstream: https://github.com/facebookresearch/sam2

## CoTracker / CoTracker3

CoTracker is an external dependency and is not vendored here. The upstream repository is distributed under **Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)**. This is a noncommercial license; do not assume that the repository's MIT or Apache-licensed components permit commercial use of CoTracker code or weights.

- Upstream: https://github.com/facebookresearch/co-tracker
- License: https://github.com/facebookresearch/co-tracker/blob/main/LICENSE

## Kuavo and robot assets

Kuavo ROS messages, SDK source, URDF files, control services, and robot drivers are external dependencies. Their licenses and safety requirements remain with their respective providers. No Kuavo proprietary source or robot weight/configuration asset is redistributed in this release.

## Scientific result files

The small JSON, CSV, and NPZ files under `validation/` are retained as provenance and reproducibility evidence for the reviewed experiments. They are not independent replacements for raw demonstrations, raw RGB-D, complete XPBD episodes, or original robot rollout logs.
