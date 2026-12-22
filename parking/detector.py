"""固定机位下，按车位中心的车窗和车身颜色面积判断占用。"""

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np


ROI_WIDTH = 72
ROI_HEIGHT = 132
CORE = np.s_[30:95, 13:59]
ROI_CORNERS = np.float32(
    [(0, 0), (ROI_WIDTH - 1, 0), (ROI_WIDTH - 1, ROI_HEIGHT - 1), (0, ROI_HEIGHT - 1)]
)
RED_THRESHOLD = 36


@dataclass(frozen=True)
class Parameters:
    binary_threshold: int = 7
    morphology_size: int = 5
    occupancy_threshold: float = 0.15

    def __post_init__(self) -> None:
        if type(self.binary_threshold) is not int or not 1 <= self.binary_threshold <= 255:
            raise ValueError("冷色二值化阈值须为 1 到 255 的整数。")
        if (
            type(self.morphology_size) is not int
            or not 1 <= self.morphology_size <= 31
            or self.morphology_size % 2 == 0
        ):
            raise ValueError("闭运算核尺寸须为 1 到 31 的奇数。")
        if not 0 <= self.occupancy_threshold <= 1:
            raise ValueError("占用判断阈值须在 0% 到 100% 之间。")


@dataclass(frozen=True)
class Slot:
    id: str
    points: tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class SlotResult:
    id: str
    points: tuple[tuple[int, int], ...]
    occupied: bool
    score: float


@dataclass
class Detection:
    slots: list[SlotResult]
    binary_before: np.ndarray
    binary_after: np.ndarray


def _orient_slot(points: np.ndarray) -> np.ndarray:
    """将车位的较短边作为校正图的上下边，并统一顶点顺序。"""
    if cv2.contourArea(points, oriented=True) < 0:
        points = points[::-1]
    following = np.roll(points, -1, axis=0)
    lengths = np.linalg.norm(following - points, axis=1)
    end = int(lengths[0] + lengths[2] > lengths[1] + lengths[3])
    opposite = end + 2
    midpoints = (points + following) / 2
    if tuple(midpoints[opposite, ::-1]) < tuple(midpoints[end, ::-1]):
        end = opposite
    return np.roll(points, -end, axis=0)


def _color_mask(roi: np.ndarray, cool_threshold: int) -> np.ndarray:
    # 中值滤波抑制椒盐噪声，高斯滤波平滑局部色差。
    smoothed = cv2.GaussianBlur(cv2.medianBlur(roi, 5), (3, 3), 0)
    blue, green, red = cv2.split(smoothed[CORE])
    # 冷色车窗通常有 G > R，强红色车漆则同时满足 R > G 和 R > B。
    cool_signal = cv2.subtract(green, red)
    red_signal = cv2.min(cv2.subtract(red, green), cv2.subtract(red, blue))
    _, cool_mask = cv2.threshold(cool_signal, cool_threshold - 1, 255, cv2.THRESH_BINARY)
    _, red_mask = cv2.threshold(red_signal, RED_THRESHOLD - 1, 255, cv2.THRESH_BINARY)
    return cv2.bitwise_or(cool_mask, red_mask)


def _project_mask(mask: np.ndarray, transform: np.ndarray, target: np.ndarray) -> None:
    """把用于检测的中心二值图投回原画面的位置。"""
    rectified = np.zeros((ROI_HEIGHT, ROI_WIDTH), dtype=np.uint8)
    rectified[CORE] = mask
    height, width = target.shape
    projected = cv2.warpPerspective(
        rectified, transform, (width, height), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_NEAREST
    )
    np.maximum(target, projected, out=target)


def detect(image: np.ndarray, slots: Sequence[Slot], parameters: Parameters = Parameters()) -> Detection:
    """接收 BGR 图像和归一化车位四边形，输出逐车位状态与两张二值图。"""
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("检测需要 8 位 BGR 彩色图像。")
    height, width = image.shape[:2]
    if height < 2 or width < 2:
        raise ValueError("图像尺寸过小，无法检测车位。")
    if not slots:
        raise ValueError("尚未配置车位，请先添加车位或加载配置。")

    before = np.zeros((height, width), dtype=np.uint8)
    after = np.zeros_like(before)
    results = []
    scale = np.float32([width - 1, height - 1])
    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (parameters.morphology_size,) * 2)
    open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

    for slot in slots:
        points = np.asarray(slot.points, dtype=np.float32) * scale
        if not cv2.isContourConvex(points) or cv2.contourArea(points) < 1:
            raise ValueError(f"车位 {slot.id} 在当前图像中必须是有效的凸四边形。")
        left, top, box_width, box_height = cv2.boundingRect(points)
        box = np.s_[top:top + box_height, left:left + box_width]
        corners = _orient_slot(points) - np.float32([left, top])
        transform = cv2.getPerspectiveTransform(corners, ROI_CORNERS)
        roi = cv2.warpPerspective(image[box], transform, (ROI_WIDTH, ROI_HEIGHT))

        # 仅统计车位中心，以减少标线、路缘和相邻车位的干扰。
        binary = _color_mask(roi, parameters.binary_threshold)
        closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, close_kernel)
        cleaned = cv2.morphologyEx(closed, cv2.MORPH_OPEN, open_kernel)
        score = cv2.countNonZero(cleaned) / cleaned.size
        occupied = score >= parameters.occupancy_threshold
        pixel_points = tuple((int(round(x)), int(round(y))) for x, y in points)
        results.append(SlotResult(slot.id, pixel_points, occupied, score))
        _project_mask(binary, transform, before[box])
        _project_mask(cleaned, transform, after[box])

    return Detection(results, before, after)
