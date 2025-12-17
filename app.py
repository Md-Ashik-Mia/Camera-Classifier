import tkinter as tk
from tkinter import simpledialog, messagebox
import cv2 as cv
import os
import PIL.Image, PIL.ImageTk
from sklearn.exceptions import NotFittedError

import model
import camera

class App:

    DEFAULT_CLASS_NAMES = ("Class 1", "Class 2")

    def __init__(self, window=tk.Tk(), window_title="Camera Classifier"):

        self.window = window
        self.window_title = window_title
        self.window.title(self.window_title)

        self.counters = [1, 1]

        self.model = model.Model()

        self.auto_predict = False

        try:
            self.camera = camera.Camera()
        except ValueError:
            self.camera = None
            tk.messagebox.showerror("Camera Error", "Unable to detect a camera. Please ensure a camera is connected.")
            # We might want to exit or allow the app to run without camera feature (but app depends heavily on it)
            # For now, let's keep self.camera as None and handle it in init_gui


        self.init_gui()

        self.delay = 15
        self.update()

        self.window.attributes("-topmost", True)
        self.window.mainloop()

    def init_gui(self):
        width = self.camera.width if self.camera else 640
        height = self.camera.height if self.camera else 480
        self.canvas = tk.Canvas(self.window, width=width, height=height)
        self.canvas.pack()

        self.btn_toggleauto = tk.Button(self.window, text="Auto Prediction", width=50, command=self.auto_predict_toggle)
        self.btn_toggleauto.pack(anchor=tk.CENTER, expand=True)

        self.classname_one = simpledialog.askstring("Classname One", "Enter the name of the first class:", parent=self.window)
        self.classname_two = simpledialog.askstring("Classname Two", "Enter the name of the second class:", parent=self.window)

        if not self.classname_one:
            self.classname_one = self.DEFAULT_CLASS_NAMES[0]
        if not self.classname_two:
            self.classname_two = self.DEFAULT_CLASS_NAMES[1]

        self.btn_class_one = tk.Button(self.window, text=self.classname_one, width=50, command=lambda: self.save_for_class(1))
        self.btn_class_one.pack(anchor=tk.CENTER, expand=True)

        self.btn_class_two = tk.Button(self.window, text=self.classname_two, width=50, command=lambda: self.save_for_class(2))
        self.btn_class_two.pack(anchor=tk.CENTER, expand=True)

        self.btn_train = tk.Button(self.window, text="Train Model", width=50, command=self.train_model)
        self.btn_train.pack(anchor=tk.CENTER, expand=True)

        self.btn_predict = tk.Button(self.window, text="Predict", width=50, command=self.predict)
        self.btn_predict.pack(anchor=tk.CENTER, expand=True)

        self.btn_reset = tk.Button(self.window, text="Reset", width=50, command=self.reset)
        self.btn_reset.pack(anchor=tk.CENTER, expand=True)

        self.class_label = tk.Label(self.window, text="CLASS")
        self.class_label.config(font=("Arial", 20))
        self.class_label.pack(anchor=tk.CENTER, expand=True)


    def auto_predict_toggle(self):
        self.auto_predict = not self.auto_predict
        label = "Auto Prediction (On)" if self.auto_predict else "Auto Prediction"
        self.btn_toggleauto.config(text=label)

    def train_model(self):
        try:
            self.model.train_model(self.counters)
            self.class_label.config(text="Model trained")
        except ValueError as exc:
            self.class_label.config(text=str(exc))

    def save_for_class(self, class_num):
        if not self.camera:
            self.class_label.config(text="Camera not connected")
            return
        ret, frame = self.camera.get_frame()
        if not ret or frame is None:
            self.class_label.config(text="No frame to save")
            return

        folder = str(class_num)
        os.makedirs(folder, exist_ok=True)

        gray = cv.cvtColor(frame, cv.COLOR_RGB2GRAY)
        resized = cv.resize(gray, model.IMAGE_SIZE, interpolation=cv.INTER_AREA)
        filename = os.path.join(folder, f'frame{self.counters[class_num - 1]}.jpg')
        cv.imwrite(filename, resized)

        self.counters[class_num - 1] += 1
        class_name = self.classname_one if class_num == 1 else self.classname_two
        self.class_label.config(text=f"Saved for {class_name}")

    def reset(self):
        for folder in ['1', '2']:
            if not os.path.isdir(folder):
                continue

            for file in os.listdir(folder):
                file_path = os.path.join(folder, file)
                if os.path.isfile(file_path):
                    os.unlink(file_path)

        self.counters = [1, 1]
        self.model = model.Model()
        self.class_label.config(text="CLASS")

    def update(self):
        if not self.camera:
             self.window.after(self.delay, self.update)
             return

        ret, frame = self.camera.get_frame()

        if ret and frame is not None:
            self.photo = PIL.ImageTk.PhotoImage(image=PIL.Image.fromarray(frame))
            self.canvas.create_image(0, 0, image=self.photo, anchor=tk.NW)
        else:
            self.class_label.config(text="Camera feed unavailable")

        if self.auto_predict:
            self.predict(frame if ret else None)

        self.window.after(self.delay, self.update)

    def predict(self, frame=None):
        if frame is None:
            if not self.camera:
                self.class_label.config(text="Camera not connected")
                return None
            ret, frame = self.camera.get_frame()
            if not ret or frame is None:
                self.class_label.config(text="Camera unavailable")
                return None

        try:
            prediction = self.model.predict(frame)
        except NotFittedError:
            self.class_label.config(text="Train the model first")
            return None
        except ValueError:
            self.class_label.config(text="Prediction error")
            return None

        if prediction == 1:
            label_text = self.classname_one
        elif prediction == 2:
            label_text = self.classname_two
        else:
            label_text = f"Class {prediction}"

        self.class_label.config(text=label_text)
        return label_text