from aegis_engine.camera_stream import CameraStream
from aegis_ui.dashboard import AegisDashboard

if __name__ == "__main__":
    # Initialize the camera stream engine
    stream = CameraStream()
    
    # Initialize the dashboard UI
    app = AegisDashboard(camera_stream=stream)
    
    # Run the application
    app.protocol("WM_DELETE_WINDOW", app.on_closing)
    app.mainloop()
