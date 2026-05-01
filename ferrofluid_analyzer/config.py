from dataclasses import dataclass, asdict
import json
from pathlib import Path

@dataclass
class ProcessingConfig:
    video_path: str = ""
    output_dir: str = "output"
    rotation_deg: float = 0.0
    crop_x: int = 0
    crop_y: int = 0
    crop_w: int = 0
    crop_h: int = 0
    zoom: float = 1.0
    brightness: float = 0.0
    contrast: float = 1.0
    gamma: float = 1.0
    blur_ksize: int = 3
    threshold_method: str = "otsu"  # otsu/manual/adaptive
    threshold_value: int = 120
    invert_binary: bool = True
    morph_open: int = 1
    morph_close: int = 2
    min_area_px: float = 50.0
    max_area_px: float = 1e12
    frame_step: int = 1
    export_frames: bool = False
    overlay_color: str = "orange" # orange/blue
    mm_per_px: float = 0.0
    known_scale_length_mm: float = 10.0
    optical_flow_grid_px: int = 24
    optical_flow_arrow_scale: float = 1.0
    optical_flow_min_mag_px: float = 0.15
    enable_optical_flow: bool = True

    def to_dict(self):
        return asdict(self)

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**data)
