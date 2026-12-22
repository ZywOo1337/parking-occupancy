"""读取图像和车位配置，绘制并导出检测结果。"""

import csv
import json
import os
from collections.abc import Iterable, Sequence
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .detector import Detection, Parameters, Slot, SlotResult


FREE_COLOR = "#55D99A"
OCCUPIED_COLOR = "#FF7479"


def read_image(path: str | Path) -> np.ndarray:
    """用字节读取绕开 OpenCV 对部分 Windows 中文路径的限制。"""
    path = Path(path)
    try:
        data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    except OSError as exc:
        raise OSError(f"无法读取图像文件：{path.name}（{exc.strerror or exc}）") from exc

    if data.size == 0:
        raise ValueError(f"图像文件为空：{path.name}")
    try:
        image = cv2.imdecode(data, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    except cv2.error as exc:
        raise ValueError(f"无法解码图像：{path.name}") from exc
    if image is None:
        raise ValueError(f"无法解码图像：{path.name}")
    return image


def validate_slots(slots: Sequence[Slot]) -> None:
    if not slots:
        raise ValueError("尚未配置车位，请先添加车位或加载配置。")

    ids = set()
    for slot in slots:
        slot_id = slot.id
        if (
            not isinstance(slot_id, str)
            or not slot_id
            or slot_id.strip() != slot_id
            or not slot_id.isprintable()
        ):
            raise ValueError("车位编号必须为非空文字，且不能包含首尾空格。")
        if slot_id in ids:
            raise ValueError(f"车位编号重复：{slot_id}")
        ids.add(slot_id)

        points = slot.points
        if len(points) != 4:
            raise ValueError(f"{slot_id} 必须包含四个顶点。")
        for point in points:
            if len(point) != 2 or any(
                type(value) not in (int, float) or not 0 <= value <= 1
                for value in point
            ):
                raise ValueError(f"{slot_id} 的顶点坐标必须为 0 到 1 之间的数值。")
        polygon = np.asarray(points, dtype=np.float32)
        if not cv2.isContourConvex(polygon) or cv2.contourArea(polygon) < 1e-8:
            raise ValueError(f"{slot_id} 必须为有效凸四边形，请按顺时针或逆时针依次选点。")


def load_config(path: str | Path) -> tuple[str, list[Slot]]:
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except OSError as exc:
        raise OSError(f"无法读取车位配置：{path.name}（{exc.strerror or exc}）") from exc
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"车位配置不是有效的 UTF-8 JSON 文件：{path.name}") from exc

    if not isinstance(data, dict) or type(data.get("version")) is not int or data["version"] != 1:
        raise ValueError("车位配置缺少有效版本，当前支持版本 1。")
    scene, entries = data.get("scene"), data.get("slots")
    if not isinstance(scene, str) or not isinstance(entries, list):
        raise ValueError("车位配置须包含场景名称和车位列表。")

    slots = []
    for index, entry in enumerate(entries, start=1):
        if not isinstance(entry, dict) or "id" not in entry:
            raise ValueError(f"车位配置的第 {index} 项缺少编号。")
        points = entry.get("points")
        if not isinstance(points, list) or any(not isinstance(point, list) for point in points):
            raise ValueError(f"车位配置的第 {index} 项缺少有效顶点列表。")
        slots.append(Slot(entry["id"], tuple(tuple(point) for point in points)))
    validate_slots(slots)
    return scene, slots


@contextmanager
def _temporary_target(path: Path, purpose: str):
    """先写入同一目录的临时文件，再替换目标文件。"""
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, prefix=".parking-", delete=False) as handle:
            temporary = Path(handle.name)
        yield temporary
        temporary.replace(path)
    except OSError as exc:
        raise OSError(f"{purpose}失败：{path.name}（{exc.strerror or exc}）") from exc
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def save_config(path: str | Path, scene: str, slots: Sequence[Slot]) -> None:
    validate_slots(slots)
    if not isinstance(scene, str):
        raise ValueError("场景名称必须为文字。")
    data = {
        "version": 1,
        "scene": scene,
        "slots": [{"id": slot.id, "points": slot.points} for slot in slots],
    }
    with _temporary_target(Path(path), "保存车位配置") as temporary:
        temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


@lru_cache(maxsize=8)
def _label_font(size: int):
    windows_fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    candidates = (
        windows_fonts / "msyh.ttc",
        windows_fonts / "simhei.ttf",
        Path("/System/Library/Fonts/PingFang.ttc"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"),
    )
    for path in candidates:
        try:
            return ImageFont.truetype(str(path), size), True
        except OSError:
            continue
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size), False
    except OSError:
        return ImageFont.load_default(), False


def annotate(image: np.ndarray, slots: Sequence[SlotResult]) -> Image.Image:
    """返回原始尺寸的 RGB 标注图，供界面和 PNG 导出复用。"""
    result = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(result, "RGBA")
    width, height = result.size
    font_size = max(12, round(min(width, height) * 0.021))
    font, chinese = _label_font(font_size)
    border = max(2, font_size // 6)
    pad_x = max(3, font_size // 3)
    pad_y = max(2, font_size // 5)
    gap = border + 2

    for slot in slots:
        color = OCCUPIED_COLOR if slot.occupied else FREE_COLOR
        draw.polygon(slot.points, fill=color + "22")
        draw.line((*slot.points, slot.points[0]), fill=color, width=border, joint="curve")

    occupied, free = ("占用", "空闲") if chinese else ("OCCUPIED", "FREE")
    for slot in slots:
        color = OCCUPIED_COLOR if slot.occupied else FREE_COLOR
        label = f"{slot.id}  {occupied if slot.occupied else free}"
        left, top, right, bottom = draw.textbbox((0, 0), label, font=font)
        label_width = right - left + 2 * pad_x
        label_height = bottom - top + 2 * pad_y
        center_x = sum(point[0] for point in slot.points) / len(slot.points)
        top_y = min(point[1] for point in slot.points)
        x = max(0, min(round(center_x - label_width / 2), width - label_width))
        y = top_y - label_height - gap
        if y < 0:
            y = min(top_y + gap, max(0, height - label_height))
        draw.rounded_rectangle(
            (x, y, x + label_width - 1, y + label_height - 1),
            radius=pad_y,
            fill="#152228F5",
            outline=color,
            width=max(1, border - 1),
        )
        draw.text((x + pad_x - left, y + pad_y - top), label, font=font, fill=color)
    return result


def save_annotated(path: str | Path, image: Image.Image) -> None:
    with _temporary_target(Path(path), "导出标注图片") as temporary:
        image.save(temporary, format="PNG")


def _csv_text(value: str) -> str:
    # 场景名、文件名和编号可能来自外部文件，按文字交给 Excel。
    if value.startswith(("=", "+", "-", "@", "\t", "\r", "\n")):
        return "'" + value
    return value


def export_csv(
    path: str | Path,
    records: Iterable[tuple[str, str, Detection, Parameters]],
) -> None:
    """每个车位一行，同时保存所在图片的统计与检测参数。"""
    with _temporary_target(Path(path), "导出 CSV") as temporary:
        with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow((
                "场景", "图片文件", "车位编号", "状态", "检测得分", "总车位数", "占用车位数",
                "空闲车位数", "占用率", "空闲车位编号", "二值化阈值", "形态学核大小", "占用判断阈值",
            ))
            for scene, filename, detection, parameters in records:
                total = len(detection.slots)
                free_ids = [slot.id for slot in detection.slots if not slot.occupied]
                occupied = total - len(free_ids)
                rate = occupied / total if total else 0.0
                for slot in detection.slots:
                    writer.writerow((
                        _csv_text(scene),
                        _csv_text(filename),
                        _csv_text(slot.id),
                        "占用" if slot.occupied else "空闲",
                        f"{slot.score:.6f}",
                        total,
                        occupied,
                        len(free_ids),
                        f"{rate:.2%}",
                        _csv_text("、".join(free_ids)),
                        parameters.binary_threshold,
                        parameters.morphology_size,
                        parameters.occupancy_threshold,
                    ))
