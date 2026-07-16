# SAD-KT model card

## Model overview

SAD-KT is a research framework for pediatric fracture detection in low-quality radiographs. It combines two stages:

1. A conditional diffusion model restores a degraded radiograph while using age and anatomical-site metadata as conditioning tokens. Its objective combines noise-prediction error with a Sobel-domain edge-preservation term.
2. A knowledge-guided detector uses age- and site-conditioned epiphyseal probability maps as a negative attention bias to reduce confusion between physiological growth plates and fracture-like structures.

This model card applies to models trained from the source code in this repository. The behavior of any trained instance depends on its dataset, labels, preprocessing, optimization, and operating threshold.

## Intended use

The code is intended for:

- reproducibility research associated with the SAD-KT article;
- controlled experiments on radiograph restoration and fracture detection;
- evaluation of epiphysis-aware attention and false-positive behavior; and
- method development by qualified researchers using appropriately governed data.

The repository is not intended for autonomous diagnosis, triage, treatment selection, patient communication, or any other direct clinical decision.

## Inputs and outputs

The restoration stage accepts a single-channel radiograph, patient age in years, and an anatomical-site identifier. It returns a restored research image. The detection stage, when configured in a detection framework, returns fracture predictions and confidence scores.

Age or anatomical-site metadata may be missing or incorrect in real workflows. Such conditions must be evaluated explicitly before deployment because they can alter both conditioning and the epiphyseal prior.

## Training data and privacy

The article evaluates the method using GRAZPEDWRI-DX and a separate clinical cohort. This repository contains no patient images, DICOM files, private manifests, or clinical records. The independent clinical cohort is not distributed because of patient privacy and institutional data-governance requirements.

Users must obtain datasets independently, follow their licenses and data-use agreements, retain only de-identified identifiers in manifests, and satisfy all applicable ethics and security requirements.

## Limitations

- Evidence reported for the accepted study should not be assumed to transfer to other institutions, scanners, age distributions, anatomical sites, acquisition protocols, or disease prevalence.
- Synthetic blur and Gaussian noise cover only part of the variation found in low-quality radiographs.
- Restoration can modify visually salient structures. The restored output must always remain traceable to the original acquisition and should never replace it in a clinical record.
- Epiphyseal priors depend on the representativeness and registration quality of the masks used to construct them.
- Incorrect age or site metadata may produce an inappropriate prior or conditioning signal.
- Performance can vary with class balance, annotation policy, preprocessing, threshold selection, software versions, and hardware.
- Subgroup behavior and failure modes require local evaluation; absence of an observed disparity in one dataset does not establish fairness elsewhere.

## Evaluation recommendations

Before any use beyond method research, evaluate the complete pipeline on a patient-disjoint external cohort representative of the intended population. Report detection sensitivity and precision together with calibration, false positives in epiphyseal regions, image-quality strata, patient-level confidence intervals, and subgroup results where sample sizes permit. Review failure cases with qualified pediatric radiology or orthopedic specialists.

## Safety and regulatory status

SAD-KT is research software. It is not a medical device and has not been cleared, approved, or certified by a medical-device regulator. Outputs require independent validation and qualified clinical oversight. The authors and contributors do not provide a warranty of fitness for clinical use.

## License

The source code is released under the Apache License 2.0. Dataset terms, model artifacts produced by users, and third-party dependencies may be subject to separate conditions.
