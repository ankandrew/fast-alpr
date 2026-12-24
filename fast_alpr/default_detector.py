"""
Default Detector module.
"""

from collections.abc import Sequence
from typing import cast

import numpy as np
import onnxruntime as ort
from open_image_models import create_detector
from open_image_models.detection.core.hub import PlateDetectorModel

from fast_alpr.base import BaseDetector, DetectionResult


class DefaultDetector(BaseDetector):
    """
    Default detector class for license plate detection using ONNX models.

    This class utilizes `create_detector` from the `open_image_models` package
    to perform detection on input frames.
    """

    def __init__(
        self,
        model_name: PlateDetectorModel = "yolo-v9-t-384-license-plate-end2end",
        conf_thresh: float = 0.4,
        providers: Sequence[str | tuple[str, dict]] | None = None,
        sess_options: ort.SessionOptions | None = None,
        batch_size: int = 1,
    ) -> None:
        """
        Initialize the DefaultDetector with the specified parameters. Uses `open-image-models`'s
        `create_detector`.

        Parameters:
            model_name: The name of the detector model. See `PlateDetectorModel` for the available
                models.
            conf_thresh: Confidence threshold for the detector. Defaults to 0.4.
            providers: The execution providers to use in ONNX Runtime. If None, the default
                providers are used.
            sess_options: Custom session options for ONNX Runtime. If None, default session options
                are used.
            batch_size: Number of images processed together in each ONNX Runtime detector call.
        """
        self.detector = create_detector(
            model=model_name,
            conf_thresh=conf_thresh,
            batch_size=batch_size,
            providers=providers,
            sess_options=sess_options,
        )

    def predict(self, frame: np.ndarray) -> list[DetectionResult]:
        """
        Perform detection on the input frame and return a list of detections.

        Parameters:
            frame: The input image/frame in which to detect license plates.

        Returns:
            A list of detection results, each containing the label,
            confidence, and bounding box of a detected license plate.
        """
        return cast(list[DetectionResult], self.detector.predict(frame))

    def predict_batch(self, frames: Sequence[np.ndarray]) -> list[list[DetectionResult]]:
        """
        Perform batched detection on a sequence of input frames.

        Parameters:
            frames: Sequence of input images/frames in which to detect license plates.

        Returns:
            A list of detection result lists, one per input frame.
        """
        if not frames:
            return []
        return cast(list[list[DetectionResult]], self.detector.predict(list(frames)))
