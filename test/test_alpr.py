"""
Test ALPR end-to-end.
"""

import warnings
from pathlib import Path

import cv2
import numpy as np
import pytest
from fast_plate_ocr.inference.hub import OcrModel
from open_image_models.detection.core.base import BoundingBox
from open_image_models.detection.core.hub import PlateDetectorModel

from fast_alpr.alpr import ALPR
from fast_alpr.base import BaseDetector, BaseOCR, DetectionResult, OcrResult

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"


@pytest.fixture(scope="module", name="alpr")
def alpr_fixture() -> ALPR:
    return ALPR(
        detector_model="yolo-v9-t-384-license-plate-end2end",
        ocr_model="cct-xs-v2-global-model",
    )


@pytest.mark.parametrize(
    "img_path, expected_plates", [(ASSETS_DIR / "test_image.png", {"5AU5341"})]
)
@pytest.mark.parametrize("detector_model", ["yolo-v9-t-384-license-plate-end2end"])
@pytest.mark.parametrize(
    "ocr_model",
    [
        "cct-s-v2-global-model",
        "cct-xs-v2-global-model",
        "cct-s-v1-global-model",
        "cct-xs-v1-global-model",
        "global-plates-mobile-vit-v2-model",
        "european-plates-mobile-vit-v2-model",
    ],
)
def test_default_alpr(
    img_path: Path,
    expected_plates: set[str],
    detector_model: PlateDetectorModel,
    ocr_model: OcrModel,
) -> None:
    # pylint: disable=too-many-locals
    im = cv2.imread(str(img_path))
    assert im is not None, "Failed to load test image"
    alpr = ALPR(
        detector_model=detector_model,
        ocr_model=ocr_model,
    )
    actual_result = alpr.predict(im)
    actual_plates = {x.ocr.text for x in actual_result if x.ocr is not None}
    assert actual_plates == expected_plates

    for res in actual_result:
        bbox = res.detection.bounding_box
        height, width = im.shape[:2]
        x1, y1 = max(bbox.x1, 0), max(bbox.y1, 0)
        x2, y2 = min(bbox.x2, width), min(bbox.y2, height)

        assert 0 <= x1 < width, f"x1 coordinate {x1} out of bounds (0, {width})"
        assert 0 <= x2 <= width, f"x2 coordinate {x2} out of bounds (0, {width})"
        assert 0 <= y1 < height, f"y1 coordinate {y1} out of bounds (0, {height})"
        assert 0 <= y2 <= height, f"y2 coordinate {y2} out of bounds (0, {height})"
        assert x1 < x2, f"x1 ({x1}) should be less than x2 ({x2})"
        assert y1 < y2, f"y1 ({y1}) should be less than y2 ({y2})"

        if res.ocr is not None:
            conf = res.ocr.confidence
            if isinstance(conf, list):
                assert all(0.0 <= x <= 1.0 for x in conf)
            elif isinstance(conf, float):
                assert 0.0 <= conf <= 1.0
            else:
                raise TypeError(f"Unexpected type for confidence: {type(conf).__name__}")


@pytest.mark.parametrize("img_path", [ASSETS_DIR / "test_image.png"])
def test_draw_predictions(img_path: Path, alpr: ALPR) -> None:
    im = cv2.imread(str(img_path))
    assert im is not None, "Failed to load test image"
    h, w, c = im.shape

    # ndarray input
    drawn_nd = alpr.draw_predictions(im.copy())
    assert isinstance(drawn_nd.image, np.ndarray)
    assert drawn_nd.image.shape == (h, w, c)
    assert drawn_nd.results

    diff_nd = cv2.absdiff(drawn_nd.image, im)
    assert int(diff_nd.sum()) > 0

    # string path input
    drawn_path = alpr.draw_predictions(str(img_path))
    assert isinstance(drawn_path.image, np.ndarray)
    assert drawn_path.image.shape == (h, w, c)
    assert drawn_path.results

    diff_path = cv2.absdiff(drawn_path.image, im)
    assert int(diff_path.sum()) > 0


def test_default_detector_no_deprecation_warning() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        ALPR(
            detector_model="yolo-v9-t-384-license-plate-end2end",
            ocr_model="cct-xs-v2-global-model",
            detector_batch_size=4,
        )
    dep_warnings = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert not dep_warnings, [str(w.message) for w in dep_warnings]


def test_predict_batch_matches_single_predict() -> None:
    img_path = ASSETS_DIR / "test_image.png"
    im = cv2.imread(str(img_path))
    assert im is not None, "Failed to load test image"
    blank = np.zeros_like(im)

    alpr = ALPR(
        detector_model="yolo-v9-t-384-license-plate-end2end",
        ocr_model="cct-xs-v2-global-model",
        detector_batch_size=2,
    )
    assert not alpr.predict_batch([])

    single = alpr.predict(im)
    batched = alpr.predict_batch([im, blank, str(img_path)])
    assert len(batched) == 3
    assert len(batched[0]) == len(single)
    assert not batched[1]
    assert len(batched[2]) == len(single)
    assert {r.ocr.text for r in batched[0] if r.ocr is not None} == {
        r.ocr.text for r in single if r.ocr is not None
    }
    assert {r.ocr.text for r in batched[2] if r.ocr is not None} == {
        r.ocr.text for r in single if r.ocr is not None
    }


def test_predict_batch_fallback_for_custom_components() -> None:
    class _SingleOnlyDetector(BaseDetector):
        def predict(self, frame: np.ndarray) -> list[DetectionResult]:
            if int(frame.sum()) == 0:
                return []
            return [
                DetectionResult(
                    label="license_plate",
                    confidence=0.9,
                    bounding_box=BoundingBox(x1=0, y1=0, x2=10, y2=10),
                )
            ]

    class _SingleOnlyOCR(BaseOCR):
        def predict(self, cropped_plate: np.ndarray) -> OcrResult | None:
            return OcrResult(text=f"P{int(cropped_plate[0, 0, 0])}", confidence=0.95)

    alpr = ALPR(detector=_SingleOnlyDetector(), ocr=_SingleOnlyOCR())
    f1 = np.full((20, 20, 3), 7, dtype=np.uint8)
    f2 = np.zeros((20, 20, 3), dtype=np.uint8)
    out = alpr.predict_batch([f1, f2])
    assert len(out) == 2
    assert len(out[0]) == 1 and out[0][0].ocr is not None and out[0][0].ocr.text == "P7"
    assert not out[1]
