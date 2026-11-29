import pandas as pd
import os
import numpy as np
import matplotlib.pyplot as plt
import sys
sys.path.append("..")
from utils.IV_equation import MinusIV
import torch
import torch.nn.functional as F
from utils.CNN_model import CNN_TwoBranch_4, CNN_General
from  pathlib import Path

PROJECT_ROOT = Path.cwd().parent
model_dir = "models"

class FullSystem:
    """
    Full system module
    1. Event detection
    2. Map_VI module
    3. IV_equation module
    4. iv_image conversion 
    5. AI model deployment
    6. Predict appliance causing the event with AI model
    """
    def __init__(self):
        self.model_dir = PROJECT_ROOT/model_dir

    def minus_and_predict(self, file, start_1, start_2):
        tru_iv = MinusIV(file = file)
        self.matrix_minus, _ = tru_iv.IV_minus_img(start_file_minuend = start_1, start_file_subtrahend = start_2)
        self.matrix_minus = np.array(self.matrix_minus).reshape(-1, 1, 33, 33)
        X2_tensor = torch.tensor(self.matrix_minus, dtype=torch.float32)
        model = model = CNN_General(num_classes=5, model_number=4)
        checkpoint_path = os.path.join(self.model_dir, "model_elastic_distortion/cnn_model_4_elastic distortion.pth")
        checkpoint = torch.load(checkpoint_path)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()

        with torch.no_grad():
            outputs = model(X2_tensor)
            probs = F.softmax(outputs, dim=1)
            confidences = torch.max(probs, dim=1).values * 100
            confidences = confidences.numpy()
            if confidences[0] < 96:
                return np.array([5]), np.array([confidences[0]])
            preds = torch.argmax(outputs, dim=1)
            return preds, confidences
    
    def plot_IV(self, start_1, start_2, file):
        y_pred, _ = self.predict(file, start_1, start_2)
        file_name = str(file).replace("\\", "/")
        file_name = file_name.split("/")[-1]
        self.matrix_minus = 255 - self.matrix_minus.reshape((2*16 + 1, 2*16 + 1))
        plt.imshow(self.matrix_minus, cmap="gray", origin="lower")
        plt.title(f'{start_1} - {start_2} {file_name} ')
        plt.show()
        print(f"Appliance predicted: {y_pred}")

    def predict(self, file, start_1, start_2):
        y_pred, confidences = self.minus_and_predict(file, start_1, start_2)
        device_dict = {
            0: "fan",
            1: "fridge",
            2: "fruit juicer",
            3: "hair drier",
            4: "computer charger",
            5: "null",
        }
        pred_label = int(y_pred[0])
        return device_dict.get(pred_label, "null"), confidences[0]