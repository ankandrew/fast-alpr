"""
Base module.
"""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from open_image_models.detection.core.base import DetectionResult


@dataclass(frozen=True)
class OcrResult:
    """
    OCR output for one cropped plate image.

    Attributes:
        text: Recognized plate text.
        confidence: OCR confidence as one value or one value per character.
        region: Optional region or country prediction.
        region_confidence: Confidence for the region prediction.
    """

    text: str
    confidence: float | list[float]
    region: str | None = None
    region_confidence: float | None = None


class BaseDetector(ABC):
    @abstractmethod
    def predict(self, frame: np.ndarray) -> list[DetectionResult]:
        """Perform detection on the input frame and return a list of detections."""

    def predict_batch(self, frames: Sequence[np.ndarray]) -> list[list[DetectionResult]]:
        """Perform detection on a sequence of frames and return detections per frame."""
        return [self.predict(frame) for frame in frames]


class BaseOCR(ABC):
    @abstractmethod
    def predict(self, cropped_plate: np.ndarray) -> OcrResult | None:
        """Perform OCR on the cropped plate image and return the recognized text and character
        probabilities."""

    def predict_batch(self, cropped_plates: Sequence[np.ndarray]) -> list[OcrResult | None]:
        """Perform OCR on a sequence of cropped plate images."""
        return [self.predict(cropped_plate) for cropped_plate in cropped_plates]
