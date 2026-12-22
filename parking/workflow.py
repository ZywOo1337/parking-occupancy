from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

from .detector import Detection, Parameters, Slot, detect
from .storage import annotate, export_csv, load_config, read_image, save_annotated

ROOT = Path(__file__).resolve().parent.parent
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
SAMPLE_VARIANTS = ("sunny", "overcast", "shadow_occlusion", "rain_wet", "impulse_noise")


def image_paths(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


@dataclass(frozen=True)
class BatchGroup:
    folder: str
    scene: str
    images: list[Path]
    slots: list[Slot]


def sample_groups(scene_key: str | None = None) -> list[BatchGroup]:
    groups = []
    for key in (scene_key,) if scene_key else ("A", "B"):
        folder = f"scene_{key}"
        scene, slots = load_config(ROOT / "configs" / f"{folder}.json")
        # 按教师压缩包的清单读取，避免把同目录的导出标注图当作原图。
        images = [ROOT / "data" / folder / f"{key}{index:02d}_{variant}.png"
                  for index, variant in enumerate(SAMPLE_VARIANTS, start=1)]
        missing = [path.name for path in images if not path.is_file()]
        if missing:
            raise ValueError(f"场景 {key} 缺少教师素材：{'、'.join(missing)}。")
        groups.append(BatchGroup(folder, scene, images, slots))
    return groups


def export_one(folder, stem, scene, source, image, result, parameters):
    folder.mkdir(parents=True, exist_ok=True)
    save_annotated(folder / f"{stem}_标注.png", annotate(image, result.slots))
    export_csv(folder / f"{stem}_检测.csv", [(scene, source, result, parameters)])


def export_batch(
    folder: Path,
    groups: Sequence[BatchGroup],
    parameters: Parameters,
    progress: Callable[[int, int, str], None] | None = None,
) -> None:
    total = sum(len(group.images) for group in groups)
    records: list[tuple[str, str, Detection, Parameters]] = []
    for group in groups:
        for path in group.images:
            image = read_image(path)
            result = detect(image, group.slots, parameters)
            export_one(folder / group.folder, path.stem, group.scene, path.name, image, result, parameters)
            records.append((group.scene, path.name, result, parameters))
            if progress:
                progress(len(records), total, path.name)
    export_csv(folder / "全部检测结果.csv", records)
