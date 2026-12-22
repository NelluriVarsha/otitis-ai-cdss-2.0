
"""
Otoscopic image quality assessment.

This module measures basic image quality indicators before classification.
Thresholds are provisional engineering defaults and must be evaluated and
tuned using training/validation data before research experiments.
"""

from pathlib import Path

import cv2
import numpy as np


def _load_image(image):
    """
    Load an image from a path or NumPy array.

    NumPy arrays are assumed to use OpenCV BGR channel ordering.
    Returns a BGR image or None if the image cannot be loaded.
    """
    if isinstance(image, (str, Path)):
        return cv2.imread(str(image), cv2.IMREAD_COLOR)

    if isinstance(image, np.ndarray):
        if image.size == 0:
            return None

        if image.dtype != np.uint8:
            if not np.issubdtype(image.dtype, np.number):
                return None
            if not np.isfinite(image).all():
                return None
            image = np.clip(image, 0, 255).astype(np.uint8)

        if image.ndim == 2:
            return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

        if image.ndim == 3 and image.shape[2] == 3:
            return image.copy()

        if image.ndim == 3 and image.shape[2] == 4:
            return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)

    return None


def assess_image_quality(
    image,
    min_width=128,
    min_height=128,
    blur_threshold=100.0,
    min_brightness=40.0,
    max_brightness=215.0,
    min_contrast=25.0,
):
    """
    Assess an otoscopic image using simple computer vision metrics.

    Metrics:
      - Resolution: image width and height
      - Blur: variance of the Laplacian
      - Brightness: mean grayscale intensity
      - Contrast: standard deviation of grayscale intensity

    Returns a dictionary containing metrics, issues, and a quality status.

    The default thresholds are provisional, not clinically validated.
    """
    result = {
        "valid": False,
        "status": "invalid",
        "width": None,
        "height": None,
        "blur_score": None,
        "brightness": None,
        "contrast": None,
        "issues": [],
        "message": "",
    }

    try:
        img = _load_image(image)

        if img is None:
            result["issues"].append("unreadable_or_invalid_image")
            result["message"] = "Image could not be loaded or has an unsupported format."
            return result

        height, width = img.shape[:2]

        if width <= 0 or height <= 0:
            result["issues"].append("invalid_dimensions")
            result["message"] = "Image dimensions are invalid."
            return result

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        blur_score = float(
            cv2.Laplacian(gray, cv2.CV_64F).var()
        )
        brightness = float(np.mean(gray))
        contrast = float(np.std(gray))

        result.update({
            "valid": True,
            "width": int(width),
            "height": int(height),
            "blur_score": round(blur_score, 2),
            "brightness": round(brightness, 2),
            "contrast": round(contrast, 2),
        })

        if width < min_width or height < min_height:
            result["issues"].append("low_resolution")

        if blur_score < blur_threshold:
            result["issues"].append("possible_blur")

        if brightness < min_brightness:
            result["issues"].append("too_dark")
        elif brightness > max_brightness:
            result["issues"].append("too_bright")

        if contrast < min_contrast:
            result["issues"].append("low_contrast")

        if result["issues"]:
            result["status"] = "review"
            result["message"] = (
                "Image quality needs review. Consider capturing another image."
            )
        else:
            result["status"] = "pass"
            result["message"] = (
                "Image passed the provisional quality checks."
            )

        return result

    except Exception as exc:
        result["issues"].append("quality_assessment_error")
        result["message"] = f"Quality assessment failed: {str(exc)}"
        return result
