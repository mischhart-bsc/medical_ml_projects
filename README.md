# Medical ML projects

Three medical imaging models on public research datasets, sharing one training loop.

> Study project. Not a medical device; never use it for diagnosis or treatment.

| Project | Input | Output | Model | Metric | Code |
|---|---|---|---|---|---|
| Brain bleed detection | head CT slice (DICOM) | any bleed + 5 types | ResNet-50 | weighted log loss, AUC | [ich.py](src/medml/ich.py) |
| Heart pumping strength | echo video | ejection fraction (%) | R(2+1)D-18 | MAE, RMSE, R² | [echo.py](src/medml/echo.py) |
| Bone age | hand X-ray + sex | age in months | ResNet-50 | MAE | [boneage.py](src/medml/boneage.py) |

Ejection fraction is the **share** of the blood in the left ventricle that is pumped out with each beat,
not the volume.

## Status

- [x] Data loading, preprocessing, models, training and test evaluation for all three
- [x] End-to-end tests on synthetic files
- [ ] Download the real data (see [docs/DATASETS.md](docs/DATASETS.md))
- [ ] Train and report results (**no model has been trained on real data yet**)
- [ ] Brain bleed: combine slice predictions into one result per exam
- [ ] Prediction script for a single new scan, video or X-ray
- [ ] Error analysis (by hemorrhage type, age, sex)

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest
```

For an NVIDIA GPU, install the CUDA build of PyTorch first, as described on [pytorch.org](https://pytorch.org/get-started/locally/).

## Training

Start with bone age: it is the smallest download that needs no registration.

```powershell
python -m medml.boneage --data data/boneage --out runs/boneage
```

```powershell
python -m medml.echo --data data/echo --out runs/echo
```

```powershell
python -m medml.ich --data data/ich --out runs/ich
```

Add `--limit 50 --epochs 1` for a quick check on real files. Each run writes `best.pt` (best validation epoch)
and `metrics.json` (history and test scores). Real training needs a GPU.

## Evaluation rules

- Brain bleed: slices are split by patient, so no patient is in both training and test.
- Heart: the dataset's own TRAIN/VAL/TEST split.
- Bone age: random 80/10/10 split of the training release.
- The test split is scored once, with the checkpoint chosen on validation.

## Data

Patient images, labels and trained weights stay out of git (see `.gitignore`). All three datasets are
restricted to non-commercial use.
