from __future__ import annotations

import argparse
from pathlib import Path

from aegis_ui import launch_dashboard
from aegis_engine.camera_stream import AegisStreamEngine, StreamConfig
from aegis_engine.privacy_vault import PrivacyConfig, PrivacyVault
from aegis_engine.upscaler import UpscaleConfig, Upscaler


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AMD Aegis: Privacy-Preserving HD Learning Hub")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index")
    parser.add_argument("--face-model", type=str, default="models/yolov8n-face.onnx", help="ONNX face detector path")
    parser.add_argument("--realesrgan-exe", type=str, default="models/realsr-ncnn-vulkan.exe", help="Real-ESRGAN/RealSR executable path")
    parser.add_argument("--preview", action="store_true", help="Show OpenCV preview window")
    parser.add_argument("--virtual-cam", action="store_true", help="Send processed frames to OBS Virtual Camera")
    parser.add_argument("--virtual-cam-backend", type=str, default="auto", choices=["auto", "obs", "unitycapture"], help="pyvirtualcam backend")
    parser.add_argument("--ui", action="store_true", help="Launch CustomTkinter dashboard")
    parser.add_argument("--no-face-blur", action="store_true", help="Disable face blurring")
    parser.add_argument("--no-upscale", action="store_true", help="Disable HD upscaling")
    parser.add_argument("--use-onnx-face", action="store_true", help="Enable ONNX face detector in addition to Haar")
    parser.add_argument("--low-res-input", action="store_true", help="Capture webcam at 640x360 and upscale for demo")
    parser.add_argument("--turbo-fps", action="store_true", help="Process every 2nd frame for higher FPS")
    parser.add_argument("--text-redaction", action="store_true", help="Enable OCR-based PII text blurring")
    parser.add_argument("--ocr-interval", type=int, default=15, help="Run OCR every N frames to balance speed")
    parser.add_argument("--flip-horizontal", action="store_true", help="Flip output horizontally")
    return parser


def main() -> None:
    try:
        args = build_parser().parse_args()
    except KeyboardInterrupt:
        return

    if args.ui:
        try:
            launch_dashboard()
        except KeyboardInterrupt:
            pass
        return

    model_path = args.face_model if Path(args.face_model).exists() else None
    candidate_exe_paths = [
        Path(args.realesrgan_exe),
        Path("models/realsr-ncnn-vulkan.exe"),
        Path("models/realesrgan-ncnn-vulkan.exe"),
    ]
    realesrgan_path = next((str(path) for path in candidate_exe_paths if path.exists()), None)

    privacy = PrivacyVault(
        PrivacyConfig(
            model_path=model_path,
            conf_threshold=0.35,
            iou_threshold=0.45,
            blur_kernel=41,
            enable_face_blur=not args.no_face_blur,
            use_onnx_face_detector=args.use_onnx_face,
            enable_text_redaction=args.text_redaction,
            ocr_interval=max(1, args.ocr_interval),
        )
    )

    upscaler = Upscaler(
        UpscaleConfig(
            target_height=1080,
            realesrgan_exe=realesrgan_path,
            enabled=not args.no_upscale,
        )
    )

    stream_engine = AegisStreamEngine(
        privacy_vault=privacy,
        upscaler=upscaler,
        config=StreamConfig(
            camera_index=args.camera,
            show_preview=args.preview,
            output_virtual_camera=args.virtual_cam,
            virtual_cam_backend=args.virtual_cam_backend,
            virtual_cam_required=args.virtual_cam and args.virtual_cam_backend != "auto",
            input_width=640 if args.low_res_input else 1280,
            input_height=360 if args.low_res_input else 720,
            process_every_n_frames=2 if args.turbo_fps else 1,
            flip_horizontal=args.flip_horizontal,
        ),
    )

    try:
        stream_engine.run()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
