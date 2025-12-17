from sklearn.exceptions import NotFittedError
from sklearn.neighbors import KNeighborsClassifier
import numpy as np
import cv2 as cv
import os

IMAGE_SIZE = (150, 112)


class Model:

    def __init__(self):
        self.model = KNeighborsClassifier(n_neighbors=1)
        self.is_trained = False

    def _extract_features_from_bgr(self, image):
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        resized = cv.resize(gray, IMAGE_SIZE, interpolation=cv.INTER_AREA)
        return resized.flatten()

    def _extract_features_from_rgb(self, frame):
        bgr = cv.cvtColor(frame, cv.COLOR_RGB2BGR)
        return self._extract_features_from_bgr(bgr)

    def train_model(self, counters):
        samples = []
        labels = []

        for class_value, folder in enumerate(['1', '2'], start=1):
            for i in range(1, counters[class_value - 1]):
                frame_path = os.path.join(folder, f'frame{i}.jpg')
                if not os.path.isfile(frame_path):
                    continue
                img = cv.imread(frame_path)
                if img is None:
                    continue

                samples.append(self._extract_features_from_bgr(img))
                labels.append(class_value)

        if not samples:
            raise ValueError("Capture at least one image per class before training.")

        features = np.stack(samples)
        target = np.array(labels, dtype=int)

        self.model = KNeighborsClassifier(n_neighbors=1)
        self.model.fit(features, target)
        self.is_trained = True
        print("Model successfully trained!")

    def predict(self, frame):
        if frame is None:
            raise ValueError("No frame provided for prediction.")
        if not self.is_trained:
            raise NotFittedError("Model has not been trained yet.")

        feature = self._extract_features_from_rgb(frame)
        prediction = self.model.predict([feature])
        return int(prediction[0])