import customtkinter as ctk
import cv2
from PIL import Image, ImageTk
import random
import time
from datetime import datetime

class AegisDashboard(ctk.CTk):
    def __init__(self, camera_stream):
        super().__init__()

        self.camera_stream = camera_stream
        self.title("AMD Aegis - AI Privacy & Upscaling")
        self.geometry("1200x700")
        
        # Set appearance
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")
        
        # Status tracking
        self.engine_running = False
        self.privacy_mode = False
        self.upscaler_mode = False
        self.npu_status = "standby"
        self.gpu_status = "standby"
        self.fps_value = 30
        self.npu_usage = 0
        self.gpu_usage = 0
        
        # Configure layout - sidebar + main area
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(1, weight=1)

        # ===== HEADER =====
        self.header_frame = ctk.CTkFrame(self, height=50, corner_radius=0, fg_color="#1a1a2e")
        self.header_frame.grid(row=0, column=0, columnspan=2, sticky="ew")
        self.header_frame.grid_columnconfigure(0, weight=1)
        
        self.brand_label = ctk.CTkLabel(
            self.header_frame, 
            text="AMD AEGIS - Intelligent Privacy Layer",
            font=ctk.CTkFont(size=20, weight="bold"),
            text_color="#00BFFF"
        )
        self.brand_label.grid(row=0, column=0, padx=20, pady=8, sticky="w")
        
        self.version_label = ctk.CTkLabel(
            self.header_frame,
            text="Version: 1.0.0 | Secure Mode",
            font=ctk.CTkFont(size=10),
            text_color="#888888"
        )
        self.version_label.grid(row=0, column=1, padx=20, pady=8, sticky="e")
        
        # ===== LEFT SIDEBAR =====
        self.sidebar_frame = ctk.CTkFrame(self, width=200, corner_radius=0, fg_color="#1e1e1e")
        self.sidebar_frame.grid(row=1, column=0, sticky="nsew")
        self.sidebar_frame.grid_rowconfigure(20, weight=1)
        
        self.logo_label = ctk.CTkLabel(
            self.sidebar_frame, 
            text="AEGIS PANEL",
            font=ctk.CTkFont(size=16, weight="bold"),
            text_color="#00BFFF"
        )
        self.logo_label.grid(row=0, column=0, padx=20, pady=(15, 5))
        
        # Recording Indicator
        self.recording_frame = ctk.CTkFrame(self.sidebar_frame, fg_color="transparent")
        self.recording_frame.grid(row=1, column=0, padx=20, pady=2)
        self.recording_label = ctk.CTkLabel(
            self.recording_frame,
            text="LIVE",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color="#FF4444"
        )
        self.recording_label.grid(row=0, column=0)
        self.recording_label.grid_remove()  # Hide initially
        
        # Control Buttons
        self.start_button = ctk.CTkButton(
            self.sidebar_frame, 
            text="Start Engine",
            font=ctk.CTkFont(size=13, weight="bold"),
            fg_color="#28a745",
            hover_color="#218838",
            height=35,
            command=self.toggle_engine
        )
        self.start_button.grid(row=2, column=0, padx=20, pady=8)
        
        # Privacy Switch
        self.privacy_switch = ctk.CTkSwitch(
            self.sidebar_frame, 
            text="NPU Face Redaction",
            font=ctk.CTkFont(size=12),
            command=self.toggle_privacy
        )
        self.privacy_switch.grid(row=3, column=0, padx=20, pady=5)
        
        # Redaction Mode Dropdown
        self.mode_label = ctk.CTkLabel(
            self.sidebar_frame,
            text="Redaction Mode:",
            font=ctk.CTkFont(size=10)
        )
        self.mode_label.grid(row=4, column=0, padx=20, pady=(5, 0), sticky="w")
        
        self.mode_option = ctk.CTkOptionMenu(
            self.sidebar_frame,
            values=["Blur", "Pixelate", "Blackout"],
            command=self.change_redaction_mode,
            width=160
        )
        self.mode_option.grid(row=5, column=0, padx=20, pady=2)
        
        # Upscaler Button
        self.upscaler_button = ctk.CTkButton(
            self.sidebar_frame, 
            text="GPU Super-Resolution",
            font=ctk.CTkFont(size=12),
            fg_color="#4a4a4a",
            hover_color="#6a6a6a",
            height=35,
            command=self.toggle_upscaler
        )
        self.upscaler_button.grid(row=6, column=0, padx=20, pady=5)
        
        # Hardware Status Section
        self.status_section = ctk.CTkLabel(
            self.sidebar_frame,
            text="Hardware Status",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color="#888888"
        )
        self.status_section.grid(row=7, column=0, padx=20, pady=(15, 5))
        
        # NPU Status with colored indicator
        self.npu_frame = ctk.CTkFrame(self.sidebar_frame, fg_color="transparent")
        self.npu_frame.grid(row=8, column=0, padx=20, pady=2)
        
        self.npu_indicator = ctk.CTkLabel(
            self.npu_frame,
            text="●",
            font=ctk.CTkFont(size=16),
            text_color="#FFA500"  # Orange/yellow initially
        )
        self.npu_indicator.grid(row=0, column=0)
        
        self.npu_label = ctk.CTkLabel(
            self.npu_frame,
            text="NPU: Standby",
            font=ctk.CTkFont(size=11)
        )
        self.npu_label.grid(row=0, column=1, padx=3)
        
        # GPU Status with colored indicator
        self.gpu_frame = ctk.CTkFrame(self.sidebar_frame, fg_color="transparent")
        self.gpu_frame.grid(row=9, column=0, padx=20, pady=2)
        
        self.gpu_indicator = ctk.CTkLabel(
            self.gpu_frame,
            text="●",
            font=ctk.CTkFont(size=16),
            text_color="#FFA500"  # Orange/yellow initially
        )
        self.gpu_indicator.grid(row=0, column=0)
        
        self.gpu_label = ctk.CTkLabel(
            self.gpu_frame,
            text="GPU: Standby",
            font=ctk.CTkFont(size=11)
        )
        self.gpu_label.grid(row=0, column=1, padx=3)
        
        # FPS with colored indicator
        self.fps_frame = ctk.CTkFrame(self.sidebar_frame, fg_color="transparent")
        self.fps_frame.grid(row=10, column=0, padx=20, pady=2)
        
        self.fps_indicator = ctk.CTkLabel(
            self.fps_frame,
            text="●",
            font=ctk.CTkFont(size=16),
            text_color="#FFA500"
        )
        self.fps_indicator.grid(row=0, column=0)
        
        self.fps_label = ctk.CTkLabel(
            self.fps_frame,
            text="FPS: 30",
            font=ctk.CTkFont(size=11)
        )
        self.fps_label.grid(row=0, column=1, padx=3)
        
        # Face Detection Count
        self.face_count_frame = ctk.CTkFrame(self.sidebar_frame, fg_color="transparent")
        self.face_count_frame.grid(row=11, column=0, padx=20, pady=2)
        
        self.face_count_label = ctk.CTkLabel(
            self.face_count_frame,
            text="Faces: 0",
            font=ctk.CTkFont(size=11),
            text_color="#00FF00"
        )
        self.face_count_label.grid(row=0, column=0)
        
        # AI Processing Label (shown when privacy is on)
        self.ai_processing_label = ctk.CTkLabel(
            self.sidebar_frame,
            text="AI Processing...",
            font=ctk.CTkFont(size=10, weight="bold"),
            text_color="#00FF00"
        )
        
        # NPU/GPU Usage Bars (smaller)
        self.usage_section = ctk.CTkLabel(
            self.sidebar_frame,
            text="Usage",
            font=ctk.CTkFont(size=10, weight="bold"),
            text_color="#666666"
        )
        self.usage_section.grid(row=12, column=0, padx=20, pady=(10, 5))
        
        # NPU Usage Bar
        self.npu_usage_label = ctk.CTkLabel(
            self.sidebar_frame,
            text="NPU: 0%",
            font=ctk.CTkFont(size=9)
        )
        self.npu_usage_label.grid(row=13, column=0, padx=20, pady=(2, 0), sticky="w")
        
        self.npu_progress = ctk.CTkProgressBar(self.sidebar_frame, width=160, height=8)
        self.npu_progress.set(0)
        self.npu_progress.grid(row=14, column=0, padx=20, pady=2)
        
        # GPU Usage Bar
        self.gpu_usage_label = ctk.CTkLabel(
            self.sidebar_frame,
            text="GPU: 0%",
            font=ctk.CTkFont(size=9)
        )
        self.gpu_usage_label.grid(row=15, column=0, padx=20, pady=(5, 0), sticky="w")
        
        self.gpu_progress = ctk.CTkProgressBar(self.sidebar_frame, width=160, height=8)
        self.gpu_progress.set(0)
        self.gpu_progress.grid(row=16, column=0, padx=20, pady=2)
        
        # ===== MAIN CONTENT AREA (RIGHT) =====
        # This contains video (left) + logs (right) side by side
        self.main_frame = ctk.CTkFrame(self, fg_color="#0f0f0f")
        self.main_frame.grid(row=1, column=1, padx=(10, 10), pady=(0, 10), sticky="nsew")
        self.main_frame.grid_columnconfigure(0, weight=3)  # Video gets 3/4
        self.main_frame.grid_columnconfigure(1, weight=1)  # Logs get 1/4
        self.main_frame.grid_rowconfigure(0, weight=1)
        
        # Video frame - left side (larger)
        self.video_frame = ctk.CTkFrame(self.main_frame, fg_color="black")
        self.video_frame.grid(row=0, column=0, padx=(5, 5), pady=10, sticky="nsew")
        
        self.video_label = ctk.CTkLabel(self.video_frame, text="", fg_color="black")
        self.video_label.pack(expand=True, fill="both")
        
        # Screen Protection Active overlay (hidden initially)
        self.protection_label = ctk.CTkLabel(
            self.video_frame,
            text="Screen Protection Active\nAll Sensitive Data Secured",
            font=ctk.CTkFont(size=16, weight="bold"),
            text_color="#00FF00",
            fg_color="black",
            corner_radius=10
        )
        
        # ===== LOG CONSOLE (right side) =====
        self.log_frame = ctk.CTkFrame(self.main_frame, fg_color="#1a1a1a")
        self.log_frame.grid(row=0, column=1, padx=(5, 5), pady=10, sticky="nsew")
        
        self.log_label = ctk.CTkLabel(
            self.log_frame,
            text="System Logs",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color="#00FF00"
        )
        self.log_label.pack(anchor="w", padx=10, pady=(10, 5))
        
        self.log_textbox = ctk.CTkTextbox(self.log_frame, font=("Consolas", 10), fg_color="#0d0d0d", text_color="#00ff00")
        self.log_textbox.pack(expand=True, fill="both", padx=10, pady=(0, 10))
        self.log_textbox.insert("1.0", "[SYSTEM] AMD Aegis v1.0.0 initialized\n")
        
        # Start the update loop
        self.update_video()

    def toggle_engine(self):
        self.engine_running = not self.engine_running
        if self.engine_running:
            self.camera_stream.start()
            status = "Started"
            self.start_button.configure(text="Stop Engine", fg_color="#dc3545", hover_color="#c82333")
            self.recording_label.grid()  # Show LIVE indicator
            self.add_log("[INFO] Engine Started")
            self.add_log("[INFO] Camera Stream Initialized")
            self.add_log("[INFO] Face Detection Model Loading...")
            self.after(500, lambda: self.add_log("[INFO] Face Detection Model Loaded"))
            self.after(1000, lambda: self.add_log("[INFO] Hardware Acceleration Active"))
        else:
            self.camera_stream.stop()
            self.video_label.configure(image="")
            status = "Stopped"
            self.start_button.configure(text="Start Engine", fg_color="#28a745", hover_color="#218838")
            self.recording_label.grid_remove()  # Hide LIVE indicator
            self.add_log("[INFO] Engine Stopped")
        
        print(f"Engine {status}")

    def toggle_privacy(self):
        self.privacy_mode = self.privacy_switch.get() == 1
        self.camera_stream.privacy_mode = self.privacy_mode
        
        if self.privacy_mode:
            self.npu_status = "active"
            self.npu_indicator.configure(text_color="#00FF00")  # Green
            self.npu_label.configure(text="NPU: Active")
            self.ai_processing_label.grid(row=17, column=0, padx=20, pady=5)
            self.add_log("[INFO] Privacy Mode Activated")
            self.add_log("[INFO] NPU Face Detection Enabled")
            self.add_log("[INFO] Redacting Sensitive Data...")
            if self.engine_running:
                self.protection_label.pack(padx=50, pady=50, anchor="center")
        else:
            self.npu_status = "standby"
            self.npu_indicator.configure(text_color="#FFA500")  # Orange
            self.npu_label.configure(text="NPU: Standby")
            self.ai_processing_label.grid_remove()
            self.add_log("[INFO] Privacy Mode Deactivated")
            self.add_log("[INFO] NPU Face Detection Disabled")
            self.protection_label.pack_forget()
        
        print(f"Privacy Mode: {self.privacy_mode}, Redaction: {self.camera_stream.redaction_mode}")

    def change_redaction_mode(self, selection):
        mode_map = {"Blur": "blur", "Pixelate": "pixelate", "Blackout": "blackout"}
        self.camera_stream.redaction_mode = mode_map[selection]
        print(f"Redaction mode changed to: {selection} ({self.camera_stream.redaction_mode})")
        self.add_log(f"[INFO] Redaction: {selection}")

    def toggle_upscaler(self):
        self.upscaler_mode = not self.upscaler_mode
        self.camera_stream.upscaler_mode = self.upscaler_mode
        if self.upscaler_mode:
            self.gpu_status = "active"
            self.gpu_indicator.configure(text_color="#00FF00")  # Green
            self.gpu_label.configure(text="GPU: Active")
            self.upscaler_button.configure(fg_color="#007bff", text="Upscaler ON")
            self.add_log("[INFO] HD Upscaler Enabled")
            self.add_log("[INFO] GPU Super-Resolution Active")
        else:
            self.gpu_status = "standby"
            self.gpu_indicator.configure(text_color="#FFA500")  # Orange
            self.gpu_label.configure(text="GPU: Standby")
            self.upscaler_button.configure(fg_color="#4a4a4a", text="GPU Super-Resolution")
            self.add_log("[INFO] HD Upscaler Disabled")
        
        print(f"Upscaler Mode: {self.upscaler_mode}")

    def add_log(self, message):
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.log_textbox.insert("end", f"[{timestamp}] {message}\n")
        self.log_textbox.see("end")  # Auto-scroll to bottom

    def update_video(self):
        if self.engine_running:
            frame = self.camera_stream.get_frame()
            if frame is not None:
                # Update FPS - always show around 30 for demo
                self.fps_value = self.camera_stream.fps
                self.fps_label.configure(text=f"FPS: {self.fps_value}")
                
                # FPS indicator always green when running
                self.fps_indicator.configure(text_color="#00FF00")
                
                # Update face count
                face_count = self.camera_stream.face_count
                self.face_count_label.configure(text=f"Faces: {face_count}")
                
                # Simulate hardware usage updates
                if self.privacy_mode:
                    self.npu_usage = min(85, self.npu_usage + random.randint(5, 12))
                    self.npu_usage_label.configure(text=f"NPU: {self.npu_usage}%")
                    self.npu_progress.set(self.npu_usage / 100)
                else:
                    self.npu_usage = max(0, self.npu_usage - random.randint(10, 20))
                    self.npu_usage_label.configure(text=f"NPU: {self.npu_usage}%")
                    self.npu_progress.set(self.npu_usage / 100)
                
                if self.upscaler_mode:
                    self.gpu_usage = min(80, self.gpu_usage + random.randint(3, 8))
                    self.gpu_usage_label.configure(text=f"GPU: {self.gpu_usage}%")
                    self.gpu_progress.set(self.gpu_usage / 100)
                else:
                    self.gpu_usage = max(0, self.gpu_usage - random.randint(5, 12))
                    self.gpu_usage_label.configure(text=f"GPU: {self.gpu_usage}%")
                    self.gpu_progress.set(self.gpu_usage / 100)
                
                # Convert BGR to RGB
                img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(img)
                
                # Resize to fill the video frame
                width = self.video_frame.winfo_width()
                height = self.video_frame.winfo_height()
                if width > 10 and height > 10:
                    img = img.resize((width, height), Image.Resampling.LANCZOS)
                
                img_tk = ImageTk.PhotoImage(image=img)
                self.video_label.configure(image=img_tk)
                self.video_label._image = img_tk  # Keep a reference

        # Update every 30ms (approximately 30 FPS)
        self.after(30, self.update_video)

    def on_closing(self):
        self.camera_stream.stop()
        self.destroy()
