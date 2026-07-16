# SAD-KT

Official source-code implementation accompanying the article:

> **Structure-Aware Diffusion and Knowledge-Guided Transformers: A Robust Framework for Pediatric Fracture Detection in Low-Quality X-rays**
> *Biomedical Signal Processing and Control* (accepted for publication)

SAD-KT combines conditional diffusion restoration with an epiphysis-aware attention bias for pediatric fracture detection. This repository provides the paper-specific model components, data utilities, training entry points, and focused tests. It contains no patient images or clinical records.

## What is included

- A 1,000-step linear diffusion schedule and deterministic four-step DDIM sampling.
- Structure-aware diffusion loss with a Sobel-domain edge term.
- Age- and anatomical-site-conditioned diffusion restoration.
- Epiphysis-aware attention primitives and age/site prior maps.
- Physics-grounded synthetic motion blur and Gaussian noise.
- Deterministic patient-disjoint manifest splitting.
- Utilities for building priors, training the restoration stage, and restoring one image.
- Unit tests for the paper-specific primitives.

## Installation

Python 3.10--3.12 is supported. A minimal editable installation is:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[test]"
```

Install the conditional diffusion model and DICOM loader when needed:

```bash
python -m pip install -e ".[diffusion,dicom,test]"
```

`requirements-paper.txt` records the software versions reported in the article. MMDetection installations also require an MMCV build compatible with the local PyTorch and CUDA versions.

## Verify the installation

Run the focused unit tests:

```bash
python -m pytest
```

Or run the dependency-light smoke test:

```bash
python tools/smoke_test.py
```

## Data manifest

The utilities use newline-delimited JSON (`.jsonl`). Image paths may be absolute or relative to the manifest file. A record used across the supplied utilities can have the following form:

```json
{"patient_id":"study-0001","clean_image":"images/study-0001.png","degraded_image":"images/study-0001-low-quality.png","age_years":8.0,"site_id":0,"site":"wrist","epiphysis_mask":"masks/study-0001.png"}
```

Required fields depend on the command:

| Utility | Required fields | Optional fields |
| --- | --- | --- |
| `split_manifest.py` | `patient_id` | all other fields are preserved |
| `build_priors.py` | `age_years`, `epiphysis_mask` | `site` (defaults to `wrist`) |
| `train_diffusion.py` | `clean_image`, `age_years` | `degraded_image`, `site_id` (defaults to `0`) |

Use only de-identified study keys in manifests. Do not commit radiographs, DICOM files, institutional metadata, or private manifests to this repository.

## Prepare data and priors

Create deterministic patient-disjoint splits:

```bash
python tools/split_manifest.py data/manifest.jsonl artifacts/splits
```

Build age- and site-conditioned epiphyseal probability maps from canonical binary masks in the training manifest:

```bash
python tools/build_priors.py \
  artifacts/splits/train.jsonl \
  artifacts/priors/epiphysis_priors.npz
```

The default age anchors are `2,5,8,11,14,17`; override them with `--age-anchors` when the study protocol requires a different grouping.

## Train and restore

Train the conditional restoration stage with the article defaults:

```bash
python tools/train_diffusion.py \
  artifacts/splits/train.jsonl \
  outputs/diffusion
```

The training utility writes `last.pt` and `config.json` to the output directory. Restore one radiograph with a compatible checkpoint:

```bash
python tools/restore.py \
  outputs/diffusion/last.pt \
  path/to/input.png \
  outputs/restored.png \
  --age 8 \
  --site-id 0
```

For DICOM input, install the `dicom` extra. The restored image is research output and must not be used as a substitute for the original diagnostic image.

## Train the knowledge-guided detector

The detector adapter targets MMDetection 3.1.0 and MMCV 2.0.0. Install an MMCV build matched to the local PyTorch and CUDA environment, then prepare the data paths used by `configs/sadkt_r50_512.py`:

```bash
python -m pip install openmim
mim install "mmcv==2.0.0"
python -m pip install "mmengine==0.8.4" "mmdet==3.1.0"
```

```text
data/grazpedwri/
  images/
  annotations/
    train.json
    validation.json
    test.json
  priors.npz
```

The annotation files follow COCO detection format. Entries in the top-level `images` array may additionally carry numeric `age_years`, string `site`, and a de-identified `patient_id`, for example:

```json
{"id":1,"file_name":"study-0001.png","width":512,"height":512,"age_years":8.0,"site":"wrist","patient_id":"study-0001"}
```

When age or site is unavailable, the prior bank uses its corresponding marginal distribution. Keep `patient_id` patient-disjoint across the training, validation, and test annotations.

Launch detector training from the repository root:

```bash
mim train mmdet configs/sadkt_r50_512.py \
  --work-dir outputs/detector
```

The configuration uses the age/site prior at `data/grazpedwri/priors.npz`. Keep data paths and geometric transforms aligned with the canonical coordinate system used to build that prior.

## Core API

```python
import torch

from sadkt.diffusion import DiffusionSchedule
from sadkt.losses import structure_aware_diffusion_loss

schedule = DiffusionSchedule()
x0 = torch.randn(1, 1, 64, 64)
noise = torch.randn_like(x0)
t = torch.tensor([42])
x_t = schedule.add_noise(x0, noise, t)

losses = structure_aware_diffusion_loss(
    predicted_noise=noise,
    target_noise=noise,
    x_t=x_t,
    x0=x0,
    alpha_bar_t=schedule.alpha_bar(t),
)
print(losses["loss"].item())
```

The four-step sampler uses timesteps `[999, 666, 333, 0]`. The Sobel kernels in the edge term are normalized by `1/8`; these details are fixed in the implementation to make runs unambiguous.

## Repository layout

```text
sadkt/
  attention.py     epiphysis-aware attention primitives
  data.py          radiograph loading and preprocessing
  degradation.py   synthetic low-quality image generation
  diffusion.py     DDPM schedule and DDIM updates
  losses.py        structure-aware diffusion objective
  metrics.py       epiphyseal false-positive metric
  model.py         conditional diffusion model
  priors.py        age/site epiphyseal prior bank
  splits.py        patient-disjoint split assignment
  mmdet_plugin/    MMDetection dataset, detector, and attention adapters
configs/            detector training configuration
tools/              preparation, training, restoration, and smoke-test utilities
tests/              focused unit tests
```

## Data and evaluation scope

The public GRAZPEDWRI-DX dataset can be obtained from its data provider under the provider's terms. The independent clinical cohort described in the article is not distributed here because of patient privacy and institutional data-governance requirements. Users are responsible for data licenses, ethics approvals, de-identification, and local security controls.

This software is intended for research and reproducibility work. It is not a medical device, has not been cleared for clinical diagnosis or treatment decisions, and should not be used without independent validation and appropriate clinical oversight. See [MODEL_CARD.md](MODEL_CARD.md) for the intended-use boundary and limitations.

## Citation

If this repository supports your work, please cite the accompanying article. Machine-readable citation metadata are provided in [CITATION.cff](CITATION.cff).

## License

Licensed under the Apache License 2.0. See [LICENSE](LICENSE).
