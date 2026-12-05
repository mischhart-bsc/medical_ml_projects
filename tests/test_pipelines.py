"""Each pipeline is run end to end on tiny synthetic files (no patient data needed)."""

import cv2
import numpy as np
import pandas as pd
import pytest
from PIL import Image
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

from medml import boneage, echo, ich

RUN = ["--epochs", "1", "--batch-size", "2", "--workers", "0", "--no-pretrained"]


def write_dicom(path, patient, pixels, intercept=-1024, signed=1, bits=16):
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = CTImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = Dataset()
    ds.file_meta = meta
    ds.PatientID = patient
    ds.Rows, ds.Columns = pixels.shape
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit = 16, bits, bits - 1
    ds.PixelRepresentation = signed
    ds.RescaleSlope, ds.RescaleIntercept = 1, intercept
    ds.PixelData = pixels.astype(np.int16 if signed else np.uint16).tobytes()
    ds.save_as(path, enforce_file_format=True)


def test_read_labels_pivots_and_drops_duplicates(tmp_path):
    rows = [(f"ID_a_{name}", int(name in ("any", "subdural"))) for name in ich.CLASSES]
    pd.DataFrame(rows + rows[:2], columns=["ID", "Label"]).to_csv(tmp_path / "l.csv", index=False)
    table = ich.read_labels(tmp_path / "l.csv")
    assert table["image"].tolist() == ["ID_a"]
    assert table.loc[0, ich.CLASSES].tolist() == [1, 0, 0, 0, 0, 1]


def test_patients_never_cross_splits():
    table = pd.DataFrame({"patient": [f"p{i // 3}" for i in range(90)]})
    train, val, test = (set(p["patient"]) for p in ich.split_by_patient(table, seed=0))
    assert not (train & val or train & test or val & test)


def test_windows_are_in_unit_range():
    out = ich.apply_windows(np.array([[-1000.0, 40.0, 3000.0]]))
    assert out.shape == (3, 1, 3)
    assert out[0, 0].tolist() == [0.0, 0.5, 1.0]


def test_twelve_bit_unsigned_files_are_corrected(tmp_path):
    # A 40 HU voxel as the faulty files store it: (40 + 1000 - 1000) mod 4096
    write_dicom(tmp_path / "x.dcm", "p", np.full((4, 4), 40), intercept=0, signed=0, bits=12)
    from pydicom import dcmread

    assert ich.to_hounsfield(dcmread(tmp_path / "x.dcm"))[0, 0] == 40


def test_short_video_is_padded():
    frames = np.arange(5)
    assert echo.sample_clip(frames, 4, 2, random_start=False).tolist() == [0, 2, 4, 4]


def test_ich_end_to_end(tmp_path):
    images = tmp_path / "stage_2_train"
    images.mkdir()
    rows = []
    for i in range(40):
        write_dicom(images / f"ID_{i}.dcm", f"p{i // 2}", np.random.randint(0, 1100, (32, 32)))
        rows += [(f"ID_{i}_{name}", i % 2) for name in ich.CLASSES]
    pd.DataFrame(rows, columns=["ID", "Label"]).to_csv(tmp_path / "stage_2_train.csv", index=False)
    result = ich.main(["--data", str(tmp_path), "--out", str(tmp_path / "run"), "--size", "64", "--limit", "4"] + RUN)
    assert np.isfinite(result["weighted_log_loss"])


def test_echo_end_to_end(tmp_path):
    (tmp_path / "Videos").mkdir()
    rows = []
    for i, split in enumerate(["TRAIN"] * 2 + ["VAL"] * 2 + ["TEST"] * 2):
        writer = cv2.VideoWriter(str(tmp_path / "Videos" / f"v{i}.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 30, (112, 112))
        assert writer.isOpened()
        for _ in range(10):
            writer.write(np.random.randint(0, 255, (112, 112, 3), dtype=np.uint8))
        writer.release()
        rows.append((f"v{i}", 40 + i, split))
    pd.DataFrame(rows, columns=["FileName", "EF", "Split"]).to_csv(tmp_path / "FileList.csv", index=False)
    result = echo.main(["--data", str(tmp_path), "--out", str(tmp_path / "run"), "--frames", "8"] + RUN)
    assert np.isfinite(result["mae"])


def test_boneage_end_to_end(tmp_path):
    (tmp_path / "train").mkdir()
    for i in range(20):
        Image.fromarray(np.random.randint(0, 255, (80, 60), dtype=np.uint8)).save(tmp_path / "train" / f"{i}.png")
    pd.DataFrame({"id": range(20), "boneage": range(60, 80), "male": [True, False] * 10}).to_csv(
        tmp_path / "train.csv", index=False
    )
    result = boneage.main(["--data", str(tmp_path), "--out", str(tmp_path / "run"), "--size", "64"] + RUN)
    assert np.isfinite(result["mae_months"])


def test_unknown_sex_value_is_rejected(tmp_path):
    pd.DataFrame({"id": [1], "boneage": [10], "male": ["?"]}).to_csv(tmp_path / "t.csv", index=False)
    with pytest.raises(ValueError):
        boneage.read_labels(tmp_path / "t.csv")
