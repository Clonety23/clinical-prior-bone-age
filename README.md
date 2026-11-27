# Clinical Prior Attention for Bone Age Assessment

This repository contains the public reference code for *Clinical prior attention for automated bone age assessment*. The method selects a developmental clinical prior from image features and combines it with multi-scale feature learning for bone age regression.

The reference package covers the inference path and the file interface used for clinical prior banks. It is intended for research review and integration work, not for clinical diagnosis.

## Method overview

The pipeline has three stages:

1. A feature encoder represents a preprocessed hand and wrist radiograph.
2. Cosine similarity against a bank of developmental prototypes selects a matching Clinical Prior Attention Matrix (CPAM).
3. The selected prior guides a regression network with a compact multi-scale attention block.

The study used 33 developmental reference groups at six-month intervals. The proposed method reported an MAE of 2.62 months on the RSNA test set and 2.96 months on the independent clinical cohort.

## Public release scope

The repository includes:

- the CPAM selection interface;
- a compact reference regression model;
- model-artifact loading and single-image inference;
- synthetic tests for the public interfaces.

The following research assets are not distributed:

- clinical radiographs or patient metadata;
- radiologist annotations and the annotation protocol;
- trained weights, feature prototypes, and CPAM files;
- the training pipeline and internal calibration settings.

The public model follows the method's high-level inference design. It is not a byte-for-byte release of the experimental implementation and cannot reproduce the reported results without the corresponding research artifacts.

## Installation

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -e .
```

For development checks:

```bash
python -m pip install -e ".[test]"
pytest
```

## Required artifacts

Inference requires two files that are deliberately excluded from version control:

- a PyTorch checkpoint containing the regressor state dictionary;
- an `.npz` prior bank with `prototypes` shaped `[G, D]` and `attention_maps` shaped `[G, H, W]` or `[G, 1, H, W]`.

For the configuration described in the paper, `G` is 33 and `D` is 512. Attention maps are resized to the input image during inference.

## Inference

The public loader expects a cropped, grayscale hand and wrist image. Raw DICOM ingestion and the study preprocessing protocol are outside the release scope.

```bash
python scripts/infer.py \
  --image path/to/preprocessed_radiograph.png \
  --checkpoint checkpoints/model.pt \
  --prior-bank artifacts/prior_bank.npz
```

Example output:

```json
{
  "bone_age_months": 126.4,
  "selected_group": 17,
  "similarity": 0.91
}
```

## Data

The RSNA Pediatric Bone Age dataset must be obtained from its official distribution channel and used under its own terms. The independent clinical cohort is not publicly available because it contains protected medical data.

Do not commit radiographs, DICOM headers, patient identifiers, model checkpoints, or derived clinical artifacts to this repository. The supplied `.gitignore` excludes the common paths and file types used for these materials.

## Citation

If this repository supports your work, cite the associated manuscript:

```text
Feng J, Kuang X, Yao H, Chen W, Xu Z, Zhang X.
Clinical prior attention for automated bone age assessment. 2026.
```

## License and intended use

The source is released for academic inspection under the terms in [LICENSE](LICENSE). It is not approved as a medical device and must not be used to make clinical decisions.


