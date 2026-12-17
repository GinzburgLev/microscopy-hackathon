"""Read registered segmentation masks without substituting annotated NeXus data."""

import json

import h5py
import numpy as np
import pytest

from bmseg import masked_image_analysis as analysis
from bmseg.io.predictions import PredictionImageDataset


def make_source(directory, image_id):
    directory.mkdir(exist_ok=True)
    path = directory / f"Os80_IIb_{image_id:02d}.nxs"
    image = np.arange(80, dtype=np.uint8).reshape(8, 10)
    # Deliberately no Event2: predictions must not require human annotations.
    with h5py.File(path, "w") as handle:
        group = handle.create_group("entry1/measurement/event1/image1/image_2d")
        group.create_dataset("real", data=image)
        for name, values in (
            ("axis_i", np.arange(10) * 2.0),
            ("axis_j", np.arange(8) * 3.0),
        ):
            axis = group.create_dataset(name, data=values)
            axis.attrs["units"] = "nm"
    return image


def test_masks_pair_by_stem_and_copy_physical_calibration(tmp_path):
    raw, masks = tmp_path / "raw", tmp_path / "masks"
    masks.mkdir()
    expected = make_source(raw, 11)
    make_source(raw, 3)
    make_source(raw, 5)
    # These corrupt files must never be opened by the prediction reader.
    (raw / "Os80_IIb_05_Basallamina.nxs").write_text("unused")
    (masks / "Os80_IIb_03_prob.npy").write_text("unused")
    (masks / "Os80_IIb_03_mask.png").write_text("unused")
    mask = np.zeros((8, 10), bool)
    mask[4, 2:8] = True
    np.save(masks / "Os80_IIb_11_mask.npy", mask)
    np.save(masks / "Os80_IIb_05_mask.npy", mask.astype(np.uint8) * 255)
    dataset = PredictionImageDataset(raw, masks)
    assert set(dataset.images) == {3, 5, 11}
    assert set(dataset.annotations) == {5, 11}
    np.testing.assert_array_equal(dataset.images[11].image, expected)
    for image_id, annotation in dataset.annotations.items():
        np.testing.assert_array_equal(annotation.image, mask)
        assert annotation.image.dtype == np.bool_
        assert annotation.pixel_width_nm == 2
        assert annotation.pixel_height_nm == 3
        assert annotation.x_nm is dataset.images[image_id].x_nm
        assert annotation.y_nm is dataset.images[image_id].y_nm
        assert annotation.path.suffix == ".npy"
        assert annotation.image.flags.writeable


@pytest.mark.parametrize(
    "data", [np.zeros((10, 8), bool), np.ones((8, 10), float) * 0.5]
)
def test_reader_rejects_misaligned_or_nonbinary_masks(tmp_path, data):
    raw, masks = tmp_path / "raw", tmp_path / "masks"
    masks.mkdir()
    make_source(raw, 5)
    np.save(masks / "Os80_IIb_05_mask.npy", data)
    with pytest.raises(ValueError):
        PredictionImageDataset(raw, masks)


def test_mask_without_raw_partner_is_an_explicit_error(tmp_path):
    raw, masks = tmp_path / "raw", tmp_path / "masks"
    masks.mkdir()
    make_source(raw, 5)
    np.save(masks / "Os80_IIb_11_mask.npy", np.zeros((8, 10), bool))
    with pytest.raises(FileNotFoundError, match="Os80_IIb_11.nxs"):
        PredictionImageDataset(raw, masks)


def test_batch_uses_prediction_reader_and_records_mask_provenance(tmp_path):
    raw, masks = tmp_path / "raw", tmp_path / "masks"
    masks.mkdir()
    make_source(raw, 5)
    make_source(raw, 11)
    mask = np.zeros((8, 10), bool)
    mask[4, 2:8] = True
    np.save(masks / "Os80_IIb_11_mask.npy", mask)
    config = analysis.load_config() | {
        "data_dir": "raw",
        "prediction_dir": "masks",
        "output_dir": "reports",
        "show": False,
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    summary = analysis.masked_image_analysis(path)
    assert summary["input"]["analyzed_image_count"] == 1
    assert summary["input"]["source_image_count"] == 2
    assert summary["input"]["annotated_image_ids"] == [11]
    record = summary["images"]["11"]
    assert record["status"] == "complete"
    assert record["input"]["source"].endswith("Os80_IIb_11.nxs")
    assert record["input"]["annotation"].endswith("Os80_IIb_11_mask.npy")
    assert record["input"]["pixel_width_nm"] == 2
    assert (tmp_path / "reports/Os80_IIb_11_thickness_tracked.csv").is_file()
    assert (tmp_path / "reports/thickness_comparison.png").is_file()
    np.testing.assert_array_equal(np.load(masks / "Os80_IIb_11_mask.npy"), mask)
