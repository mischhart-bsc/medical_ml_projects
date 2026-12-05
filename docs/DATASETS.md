# Datasets

All three are free of charge, for **non-commercial use only**. None may be committed to this repository.
Facts below were read from the linked pages on 2026-12-05; read the full terms before downloading.

## 1. RSNA Intracranial Hemorrhage Detection (head CT)

- Pages: [RSNA challenge](https://www.rsna.org/artificial-intelligence/ai-image-challenge/RSNA-Intracranial-Hemorrhage-Detection-Challenge-2019),
  [AWS Open Data entry](https://registry.opendata.aws/rsna-intracranial-hemorrhage-detection/)
- Download: [Kaggle competition](https://www.kaggle.com/competitions/rsna-intracranial-hemorrhage-detection/data)
  (account and rule acceptance needed) or [RSNA MIRA](https://mira.rsna.org/dataset/1) (controlled access)
- Content: more than 25,000 CT exams, DICOM slices and CSV labels
- Size: not stated on the pages above. Expect hundreds of GB; check before downloading.
- Terms: non-commercial, including academic research and education; no redistribution of any part;
  no attempt to identify patients
- Cite: Flanders et al., *Radiology: Artificial Intelligence* 2020, [10.1148/ryai.2020190211](https://doi.org/10.1148/ryai.2020190211)

Expected layout:

```
data/ich/
  stage_2_train.csv
  stage_2_train/ID_*.dcm
```

## 2. EchoNet-Dynamic (echocardiogram video)

- Page: [echonet.github.io/dynamic](https://echonet.github.io/dynamic)
- Download: [Stanford AIMI portal](https://stanford.redivis.com/datasets/66s1-2hsmzj5rn) (register and accept the Research Use Agreement; each person registers individually)
- Content: 10,030 apical four-chamber videos at 112x112 with ejection fraction, volumes and tracings
- Terms: non-commercial personal research only; no redistribution, no sharing of the download link,
  no derivative works; not for clinical use. **Do not publish trained weights** without checking that the agreement allows it.
- Cite: Ouyang et al., *Nature* 2020, [10.1038/s41586-020-2145-8](https://doi.org/10.1038/s41586-020-2145-8)
- Use only the official portal. Copies on other hosting sites are not authorised by these terms.

Expected layout:

```
data/echo/
  FileList.csv        (columns used: FileName, EF, Split)
  Videos/*.avi
```

## 3. RSNA Pediatric Bone Age (hand X-ray)

- Page: [RSNA challenge](https://www.rsna.org/artificial-intelligence/ai-image-challenge/rsna-pediatric-bone-age-challenge-2017)
- Direct downloads (no login stated):
  [training images, 9.6 GB](https://s3.amazonaws.com/east1.public.rsna.org/AI/2017/Bone+Age+Training+Set.zip),
  [training labels](https://s3.amazonaws.com/east1.public.rsna.org/AI/2017/Bone+Age+Training+Set+Annotations.zip)
- Content: 12,611 training radiographs
- Terms: academic research, education and other non-commercial purposes, with attribution
  (see the terms document linked on the page)
- Cite: Halabi et al., *Radiology* 2018;290(2):498-503

Expected layout:

```
data/boneage/
  train.csv           (columns used: id, boneage, male)
  train/<id>.png
```

## Not yet checked against the real files

The loaders have only been run on synthetic data. After downloading, confirm the file names and
column names above match, especially for the bone age label file.
