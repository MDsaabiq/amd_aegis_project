import customtkinter as ctk
import cv2
from PIL import Image, ImageTk

class AegisDashboard(ctk.CTk):
    def __init__(self, camera_stream):
        super().__init__()

        self.camera_stream = camera_stream
        self.title("AMD Aegis - AI Privacy & Upscaling")
        self.geometry("1100x600")

        # Configure layout
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # Sidebar (Left)
        self.sidebar_frame = ctk.CTkFrame(self, width=200, corner_radius=0)
        self.sidebar_frame.grid(row=0, column=0, sticky="nsew")
        self.sidebar_frame.grid_rowconfigure(5, weight=1)

        self.logo_label = ctk.CTkLabel(self.sidebar_frame, text="AEGIS PANEL", font=ctk.CTkFont(size=20, weight="bold"))
        self.logo_label.grid(row=0, column=0, padx=20, pady=(20, 10))

        self.start_button = ctk.CTkButton(self.sidebar_frame, text="Start Engine", command=self.toggle_engine)
        self.start_button.grid(row=1, column=0, padx=20, pady=10)

        self.privacy_switch = ctk.CTkSwitch(self.sidebar_frame, text="Enable NPU Face/Text Redaction", command=self.toggle_privacy)
        self.privacy_switch.grid(row=2, column=0, padx=20, pady=10)

        self.upscaler_switch = ctk.CTkSwitch(self.sidebar_frame, text="Enable GPU Super-Resolution", command=self.toggle_upscaler)
        self.upscaler_switch.grid(row=3, column=0, padx=20, pady=10)

        # Hardware Status
        self.status_frame = ctk.CTkFrame(self.sidebar_frame, fg_color="transparent")
        self.status_frame.grid(row=4, column=0, padx=20, pady=20)
        
        self.npu_label = ctk.CTkLabel(self.status_frame, text="NPU: Active", font=ctk.CTkFont(size=12))
        self.npu_label.grid(row=0, column=0, sticky="w")
        
        self.gpu_label = ctk.CTkLabel(self.status_frame, text="GPU: Standby", font=ctk.CTkFont(size=12))
        self.gpu_label.grid(row=1, column=0, sticky="w")
        
        self.fps_label = ctk.CTkLabel(self.status_frame, text="FPS: 30", font=ctk.CTkFont(size=12))
        self.fps_label.grid(row=2, column=0, sticky="w")

        # Main Canvas (Right)
        self.main_frame = ctk.CTkFrame(self)
        self.main_frame.grid(row=0, column=1, padx=20, pady=20, sticky="nsew")
        
        self.video_label = ctk.CTkLabel(self.main_frame, text="")
        self.video_label.pack(expand=True, fill="both")

        self.engine_running = False
        self.update_video()

    def toggle_engine(self):
        self.engine_running = not self.engine_running
        if self.engine_running:
            self.camera_stream.start()
            status = "Started"
        else:
            self.camera_stream.stop()
            self.video_label.configure(image="")
            status = "Stopped"
        
        print(f"Engine {status}")
        self.start_button.configure(text="Stop Engine" if self.engine_running else "Start Engine")

    def toggle_privacy(self):
        self.camera_stream.privacy_mode = self.privacy_switch.get() == 1
        print("Privacy Mode Activated" if self.camera_stream.privacy_mode else "Privacy Mode Deactivated")

    def toggle_upscaler(self):
        print("HD Upscaler Enabled" if self.upscaler_switch.get() == 1 else "HD Upscaler Disabled")

    def update_video(self):
        if self.engine_running:
            frame = self.camera_stream.get_frame()
            if frame is not None:
                # Convert BGR to RGB
                img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(img)
                
                # Resize to fit canvas
                width = self.main_frame.winfo_width()
                height = self.main_frame.winfo_height()
                if width > 10 and height > 10:
                    img = img.resize((width, height), Image.Resampling.LANCZOS)
                
                img_tk = ImageTk.PhotoImage(image=img)
                self.video_label.configure(image=img_tk)
                self.video_label._image = img_tk  # Keep a reference

        self.after(10, self.update_video)

    def on_closing(self):
        self.camera_stream.stop()
        self.destroy()
