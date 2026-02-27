from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


@dataclass
class UpscaleConfig:
    target_height: int = 1080
    interpolation: int = cv2.INTER_CUBIC
    realesrgan_exe: Optional[str] = None


class Upscaler:
    def __init__(self, config: UpscaleConfig) -> None:
        self.config = config

    def upscale_frame(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        if h >= self.config.target_height:
            return frame
        scale = self.config.target_height / float(h)
        target_w = int(w * scale)
        return cv2.resize(frame, (target_w, self.config.target_height), interpolation=self.config.interpolation)

    def upscale_image_with_realesrgan(self, input_image: str, output_dir: str, scale: int = 4) -> bool:
        if not self.config.realesrgan_exe:
            return False

        exe = Path(self.config.realesrgan_exe)
        if not exe.exists():
            return False

        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        command = [
            str(exe),
            "-i",
            str(input_image),
            "-o",
            str(output_path),
            "-s",
            str(scale),
        ]

        try:
            completed = subprocess.run(command, check=False, capture_output=True, text=True)
            return completed.returncode == 0
        except Exception:
            return False
