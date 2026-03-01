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
    interpolation: int = cv2.INTER_LINEAR
    realesrgan_exe: Optional[str] = None
    enabled: bool = True


class Upscaler:
    def __init__(self, config: UpscaleConfig) -> None:
        self.config = config
        self.use_opencl = False
        self.use_cuda = False
        self.backend = "CPU"
        try:
            self.use_cuda = bool(hasattr(cv2, "cuda") and cv2.cuda.getCudaEnabledDeviceCount() > 0)
            if self.use_cuda:
                self.backend = "CUDA"
        except Exception:
            self.use_cuda = False
        try:
            self.use_opencl = bool(cv2.ocl.haveOpenCL())
            if self.use_opencl:
                cv2.ocl.setUseOpenCL(True)
                if not self.use_cuda:
                    self.backend = "OpenCL"
        except Exception:
            self.use_opencl = False

    def upscale_frame(self, frame: np.ndarray) -> np.ndarray:
        if not self.config.enabled:
            return frame
        h, w = frame.shape[:2]
        if h >= self.config.target_height:
            return frame
        scale = self.config.target_height / float(h)
        target_w = int(w * scale)
        if self.use_cuda:
            try:
                gpu = cv2.cuda_GpuMat()
                gpu.upload(frame)
                resized_gpu = cv2.cuda.resize(gpu, (target_w, self.config.target_height), interpolation=self.config.interpolation)
                return resized_gpu.download()
            except Exception:
                self.use_cuda = False
                self.backend = "OpenCL" if self.use_opencl else "CPU"
        if self.use_opencl:
            try:
                umat = cv2.UMat(frame)
                resized = cv2.resize(umat, (target_w, self.config.target_height), interpolation=self.config.interpolation)
                return resized.get()
            except Exception:
                pass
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
