"""Image-only candidates for the paired detector experiments."""

import cv2 as cv
import numpy as np

from .detectors import pixel_median
from .live_detection import LiveDroneSearch


def grain_level(gray):
    sample = gray[::2, ::2]
    return pixel_median(cv.absdiff(sample, cv.medianBlur(sample, 3)))


def guided_luma(luma, grain):
    source = luma.astype(np.float32)
    kernel = (5, 5)
    level = cv.blur(source, kernel)
    variance = np.maximum(0, cv.blur(source * source, kernel) - level * level)
    regularizer = max(8., grain * .9) ** 2
    slope = variance / (variance + regularizer)
    result = cv.blur(slope, kernel) * source + cv.blur((1 - slope) * level, kernel)
    return np.clip(np.rint(result), 0, 255).astype(np.uint8)


def guided_luma_opencv(luma, grain):
    source = luma.astype(np.float32)
    kernel = (5, 5)
    level = cv.blur(source, kernel)
    variance = cv.subtract(cv.blur(cv.multiply(source, source), kernel), cv.multiply(level, level))
    cv.max(variance, 0, dst=variance)
    slope = cv.divide(variance, cv.add(variance, max(8., grain * .9) ** 2))
    mean_slope = cv.blur(slope, kernel)
    intercept = cv.blur(cv.multiply(cv.subtract(1., slope), level), kernel)
    return cv.convertScaleAbs(cv.add(cv.multiply(mean_slope, source), intercept))


def fast_guided_luma(luma, grain):
    height, width = luma.shape
    small = cv.resize(luma, (max(1, width // 2), max(1, height // 2)), interpolation=cv.INTER_AREA).astype(np.float32)
    kernel = (3, 3)
    level = cv.blur(small, kernel)
    variance = np.maximum(0, cv.blur(small * small, kernel) - level * level)
    slope = variance / (variance + max(8., grain * .9) ** 2)
    # Estimate the coefficients cheaply, then apply them to the original pixels.
    alpha = cv.resize(cv.blur(slope, kernel), (width, height), interpolation=cv.INTER_LINEAR)
    beta = cv.resize(cv.blur((1 - slope) * level, kernel), (width, height), interpolation=cv.INTER_LINEAR)
    return cv.convertScaleAbs(cv.add(cv.multiply(luma, alpha, dtype=cv.CV_32F), beta))


def denoise_edges(frame, gray, base, mode):
    """Use a luminance-only replacement for the existing Gaussian denoiser."""
    noise = grain_level(gray)
    if noise < 8:
        return base(frame, gray)
    color = cv.cvtColor(frame, cv.COLOR_BGR2YCrCb)
    if mode == "guided":
        luma = guided_luma(gray, noise)
    elif mode == "guided-opencv":
        luma = guided_luma_opencv(gray, noise)
    elif mode == "fast-guided":
        luma = fast_guided_luma(gray, noise)
    elif mode == "bilateral":
        luma = cv.bilateralFilter(gray, 5, max(12., noise * 1.5), 1.5)
    elif mode == "nonlocal":
        luma = cv.fastNlMeansDenoising(gray, None, max(6., noise * .8), 3, 9)
    else:
        raise ValueError(f"Unknown image filter {mode}.")
    color[:, :, 0] = luma
    color[:, :, 1:] = cv.GaussianBlur(color[:, :, 1:], (3, 3), .65)
    prepared = cv.cvtColor(color, cv.COLOR_YCrCb2BGR)
    if pixel_median(gray[::2, ::2]) < 52:
        prepared = cv.LUT(prepared, base.__self__.gray_lut)
    return prepared


class DetailModel:
    def __init__(self, wide, source, prepare, mode):
        self.wide = wide
        self.source = source
        self.prepare = prepare
        self.mode = mode

    def infer(self, cropped, *, offset):
        left, top = offset
        height, width = cropped.shape[:2]
        raw = self.source[top:top + height, left:left + width]
        gray = cv.cvtColor(raw, cv.COLOR_BGR2GRAY)
        if grain_level(gray) >= 8:
            cropped = denoise_edges(raw, gray, self.prepare, self.mode)
        return self.wide.infer(cropped, offset=offset)


def regional_guided(wide, phase, original, prepared, full, base, mode):
    detail = DetailModel(wide, original, base, mode)
    return LiveDroneSearch(detail, None, 1, phase, False).scan(prepared, full)


class ProposalCropSearch(LiveDroneSearch):
    """Use original pixels from a narrower crop when the wide view has a small cue."""

    def scan(self, frame, whole):
        height, width = frame.shape[:2]
        small = [d for d in whole if d.score >= .17 and d.box[2] - d.box[0] < .09 * width]
        if self.region_budget != 1 or not small:
            return super().scan(frame, whole)
        cue = max(small, key=lambda d: d.score)
        cx, cy = (cue.box[:2] + cue.box[2:]) * .5
        crop_width, crop_height = round(width * .46), round(height * .46)
        left = max(0, min(width - crop_width, round(cx - crop_width / 2)))
        top = max(0, min(height - crop_height, round(cy - crop_height / 2)))
        right, bottom = left + crop_width, top + crop_height
        found = self.wide.infer(frame[top:bottom, left:right], offset=(left, top))
        inside = [d for d in found if
                  (left == 0 or d.box[0] >= left + 3) and
                  (top == 0 or d.box[1] >= top + 3) and
                  (right == width or d.box[2] <= right - 3) and
                  (bottom == height or d.box[3] <= bottom - 3)]
        return self.corroborate((whole, inside))
