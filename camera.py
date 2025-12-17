import cv2 as cv

class Camera:

    def __init__(self):
        # Try indices 0 and 1, and prefer DSHOW on Windows for faster initialization
        self.camera = None
        for index in [0, 1]:
            try:
                # Try with CAP_DSHOW first on Windows
                cap = cv.VideoCapture(index, cv.CAP_DSHOW)
                if cap.isOpened():
                    self.camera = cap
                    break
                else:
                    cap.release()
                
                # Fallback to default backend
                cap = cv.VideoCapture(index)
                if cap.isOpened():
                    self.camera = cap
                    break
                else:
                    cap.release()
            except Exception:
                continue
        
        if self.camera is None or not self.camera.isOpened():
            raise ValueError("Unable to open camera!")

        self.width = self.camera.get(cv.CAP_PROP_FRAME_WIDTH)
        self.height = self.camera.get(cv.CAP_PROP_FRAME_HEIGHT)

    def __del__(self):
        if self.camera and self.camera.isOpened():
            self.camera.release()

    def get_frame(self):
        if self.camera and self.camera.isOpened():
            ret, frame = self.camera.read()

            if ret:
                return (ret, cv.cvtColor(frame, cv.COLOR_BGR2RGB))
            else:
                return (ret, None)
        else:
            return False, None