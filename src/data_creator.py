import pandas as pd
import os
import numpy as np
import matplotlib.pyplot as plt
import sys
sys.path.append("..")
from utils.IV_equation import MinusIV
from utils.Map_IV import MapIV_2
from pathlib import Path
import random
import cv2

# Defining project folder and project root
PROJECT_ROOT = Path.cwd().parent
data_info = "data/raw_data/test_data_info.csv"
train_data = "data/train"
test_data = "data/test"
data_dir = "data"

data_info = PROJECT_ROOT/data_info
train_data = PROJECT_ROOT/train_data
test_data = PROJECT_ROOT/test_data
data_dir = PROJECT_ROOT/data_dir

# Initiating device list and device label
device_list = ["fan", "fridge", "fruit juicer", "hair drier", "computer charger"]

device_dict = {
    0: "Fan",
    1: "Fridge",
    2: "Fruit juicer",
    3: "Hair drier",
    4: "Computer charger",
}
label_dict = {v.lower(): k for k, v in device_dict.items()}


class DataCreator:
    """
    Data creator class.
    There main function:
        Create training dataset Testing dataset.
        Create data augmentation function
        Plotting sample from training and testing dataset
    """
    
    def __init__(self, data_info = data_info, train_folder = train_data, test_folder = test_data, data_augmented = "binary"):
        self.info_df = pd.read_csv(data_info)
        self.info_df = self.info_df[self.info_df["Event_label"] != -1]
        self.train_folder = train_folder
        self.test_folder = test_folder
        self.device_dict = device_dict
        self.data_dir = data_dir
        self.data_augmented = data_augmented
    
    def create_test_set(self):
        """
        Create testing dataset.
        """
        all_lines = []
        
        for idx , row in self.info_df.iterrows():
            if idx % 1000 == 0:
                print(f"Processing row {idx} of {len(self.info_df)}")
            data_file = row["data_id"]
            file = f"{data_file}.csv"
            event_id = row["event_id"]
            appliance = str(row["Event_appliance"]).lower()
            start_1 = int(row["start_1"])
            start_2 = int(row["start_2"])
            label = int(row["Event_label"])
            minus_iv = MinusIV(file, plot=False, data_augmented=self.data_augmented)

            matrix_minus, _ = minus_iv.IV_minus_img(start_file_minuend = start_2,
                                                                        start_file_subtrahend = start_1)
            line = [data_file, event_id, appliance, label, start_2, start_1] + matrix_minus.tolist()
            all_lines.append(line)

        if all_lines:
            columns = ["data_file", "event_id", "appliance", "label", "start_minuend", "start_subtrahend"] + [f"P{i}" for i in range(33*33)]
            all_data_df = pd.DataFrame(all_lines, columns=columns)
            if self.data_augmented == "blur":
                all_data_df.to_csv(os.path.join(self.test_folder, "test_data_binary.csv"), index=False)
            else:
                all_data_df.to_csv(os.path.join(self.test_folder, "test_data_blur.csv"), index=False)

    def test_testing_data(self, label=3, n_samples=10):
        """
        Plotting testing dataset
        Input:
            Label: Label/Appliance V-I trajectory that want to samples
            n_samples: Number of samples
        """
        if self.data_augmented == "blur":
            file_path = os.path.join(self.test_folder, "test_data_blur.csv")
        else:
            file_path = os.path.join(self.test_folder, "test_data_binary.csv")
        test_df = pd.read_csv(file_path)
        test_dev = test_df[test_df["label"] == label]
        if len(test_dev) == 0:
            print(f"No samples found for label {label}")
            return
        lines = np.random.choice(
            len(test_dev),
            size=min(n_samples, len(test_dev)),
            replace=False
        )
        device = device_dict[label]
        n_cols = 5
        n_rows = int(np.ceil(len(lines) / n_cols))
        fig, axes = plt.subplots(
            n_rows, n_cols,
            figsize=(15, 3 * n_rows)
        )
        axes = np.array(axes).flatten()
        for i, line in enumerate(lines):
            matrix_event = test_dev.iloc[line, 6:].values.reshape(33, 33)
            matrix_event = 255 - matrix_event
            matrix = np.array(matrix_event, dtype=np.uint8)
            axes[i].imshow(matrix, cmap="gray", origin="lower")
            axes[i].set_title(
                f"Label: {label} ({device})",
                fontsize=10
            )
            axes[i].axis("off")
        # Hide unused subplots
        for i in range(len(lines), len(axes)):
            axes[i].axis("off")
        fig.suptitle(
            f"Testing Samples - Label {label} ({device})",
            fontsize=15,
            fontweight="bold"
        )
        plt.tight_layout()
        plt.show()

    def create_train_set(self):
        """
        Creating test set and choose data augmentation method.
            "binary": Binary image no data augmentation method
            "blur": Black white image using blurring method
            "random affine": Move the image randomly a small distance (5% of the size)along the x, y axis
                         Apply slight zooming/shrinking onto the image
            "random rotation": Perform slight rotation of the image
            "elastic distortion": Mild elastic / grid distortion to simulate subtle trajectory/stroke variations
        Each create_..._train_set() performing creating that set according to data augmentation method.
        """
        if self.data_augmented == "binary":
            self.create_binary_train_set()
        elif self.data_augmented == "blur":
            self.create_blur_train_set()
        elif self.data_augmented == "random affine":
            self.create_random_affine_train_set()
        elif self.data_augmented == "random rotation":
            self.create_random_rotation_train_set()
        elif self.data_augmented == "elastic distortion":
            self.create_elastic_distortion_train_set()


    def create_binary_train_set(self):
        """
        Create binary image training dataset without data augmentation
        """
        all_df = []
        COLS = ["file", "start", "Label"] + [f"P{i}" for i in range(33 * 33)]
        for device in device_list:
            all_lines = []
            file = f"{device}_event_no.csv"
            label = label_dict[device]
            map_iv = MapIV_2(file, plot=False, data_augmented=False)

            for start_file in range(10000, 80000, 500):
                matrix, _ = map_iv.return_IV_image(start=start_file)
                line = [file, start_file, label] + matrix.tolist()
                all_lines.append(line)

            print(f"Xong {device}")
            
            if all_lines:
                all_df.append(pd.DataFrame(all_lines, columns=COLS))

        all_data_df = pd.concat(all_df, ignore_index=True)
        all_data_df.to_csv(os.path.join(self.train_folder, "train_data_binary.csv"), index=False)
        return all_data_df

    def create_blur_train_set(self):
        """
        Create training dataset applying blur on each image
        """
        all_df = []
        COLS = ["file", "start", "Label"] + [f"P{i}" for i in range(33 * 33)]
        for device in device_list:
            all_lines = []
            file = f"{device}_event_no.csv"
            label = label_dict[device]
            map_iv = MapIV_2(file, plot=False, data_augmented=True)

            for start_file in range(10000, 80000, 500):
                matrix, _ = map_iv.return_IV_image(start=start_file)
                line = [file, start_file, label] + matrix.tolist()
                all_lines.append(line)

            print(f"Xong {device}")
            
            if all_lines:
                all_df.append(pd.DataFrame(all_lines, columns=COLS))

        all_data_df = pd.concat(all_df, ignore_index=True)
        all_data_df.to_csv(os.path.join(self.train_folder, "train_data_blur.csv"), index=False)
        return all_data_df

    def create_random_affine_train_set(self, n_aug_per_sample: int = 1):
        """
        Training dataset with random affine data augmentation method
        """
        all_df = []
        COLS = ["file", "start", "Label"] + [f"P{i}" for i in range(33 * 33)]
        for device in device_list:
            all_lines = []
            file = f"{device}_event_no.csv"
            label = label_dict[device]
            map_iv = MapIV_2(file, plot=False, data_augmented=False)

            for start_file in range(10000, 80000, 500):
                matrix, _ = map_iv.return_IV_image(start=start_file)
                base_2d = np.asarray(matrix).reshape(33, 33)
                line = [file, start_file, label] + matrix.tolist()
                all_lines.append(line)
                for _ in range(n_aug_per_sample):
                    aug_2d = self.augment_random_affine(base_2d)
                    line = [file, start_file, label] + aug_2d.flatten().tolist()
                    all_lines.append(line)
            print(f"Xong {device}")
            
            if all_lines:
                all_df.append(pd.DataFrame(all_lines, columns=COLS))

        all_data_df = pd.concat(all_df, ignore_index=True)
        all_data_df.to_csv(os.path.join(self.train_folder, "train_data_random_affine.csv"), index=False)
        return all_data_df

    def augment_random_affine(self, matrix_2d: np.ndarray,
                        max_shift: int = 2,
                        scale_range: tuple[float, float] = (0.94, 1.06),
                        max_angle: float = 6.0,
                        p_apply: float = 0.7) -> np.ndarray:
        """
        matrix_2d: np.ndarray shape (33, 33)
        Output: np.ndarray shape (33, 33)
        """
        img = np.asarray(matrix_2d, dtype=np.uint8).reshape(33, 33)

        if random.random() > p_apply:
            return img

        h, w = img.shape  # 33, 33
        cx, cy = (w - 1) / 2.0, (h - 1) / 2.0

        angle = random.uniform(-max_angle, max_angle)
        scale = random.uniform(scale_range[0], scale_range[1])
        dx = random.uniform(-max_shift, max_shift)
        dy = random.uniform(-max_shift, max_shift)

        M = cv2.getRotationMatrix2D((cx, cy), angle, scale)
        M[0, 2] += dx
        M[1, 2] += dy

        aug = cv2.warpAffine(
            img,
            M,
            (w, h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

        # Đảm bảo strict binary 0 / 255
        return np.where(aug >= 128, 255, 0).astype(np.uint8)
    
    def create_random_rotation_train_set(self, n_aug_per_sample: int = 1):
        """
        Training dataset with random rotation data augmentation method.
        """
        all_df = []
        COLS = ["file", "start", "Label"] + [f"P{i}" for i in range(33 * 33)]
        for device in device_list:
            all_lines = []
            file = f"{device}_event_no.csv"
            label = label_dict[device]
            map_iv = MapIV_2(file, plot=False, data_augmented=False)

            for start_file in range(10000, 80000, 500):
                matrix, _ = map_iv.return_IV_image(start=start_file)
                base_2d = np.asarray(matrix).reshape(33, 33)
                line = [file, start_file, label] + matrix.tolist()
                all_lines.append(line)
                for _ in range(n_aug_per_sample):
                    aug_2d = self.augment_random_rotation(base_2d)
                    line = [file, start_file, label] + aug_2d.flatten().tolist()
                    all_lines.append(line)
            print(f"Xong {device}")
            
            if all_lines:
                all_df.append(pd.DataFrame(all_lines, columns=COLS))

        all_data_df = pd.concat(all_df, ignore_index=True)
        all_data_df.to_csv(os.path.join(self.train_folder, "train_data_random_rotation.csv"), index=False)
        return all_data_df

    def augment_random_rotation(
        self,
        matrix_2d: np.ndarray,
        max_angle: float = 6.0,
        p_apply: float = 0.7
    ) -> np.ndarray:
        """
        matrix_2d: np.ndarray, shape (33, 33), binary values 0 or 255.

        Randomly rotate the image between -max_angle and +max_angle.
        Returns a binary image with values 0 or 255.
        """

        img = np.asarray(matrix_2d, dtype=np.uint8).reshape(33, 33)

        if random.random() > p_apply:
            return img.copy()

        h, w = img.shape
        cx, cy = (w - 1) / 2.0, (h - 1) / 2.0

        angle = random.uniform(-max_angle, max_angle)

        M = cv2.getRotationMatrix2D(
            (cx, cy),
            angle,
            1.0
        )

        aug = cv2.warpAffine(
            img,
            M,
            (w, h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0
        )

        return np.where(aug >= 128, 255, 0).astype(np.uint8)

    def create_elastic_distortion_train_set(self, n_aug_per_sample: int = 1):
        """
        Training dataset with elastic distortion data augmentation method.
        """
        all_df = []
        COLS = ["file", "start", "Label"] + [f"P{i}" for i in range(33 * 33)]
        for device in device_list:
            all_lines = []
            file = f"{device}_event_no.csv"
            label = label_dict[device]
            map_iv = MapIV_2(file, plot=False, data_augmented=False)

            for start_file in range(10000, 80000, 500):
                matrix, _ = map_iv.return_IV_image(start=start_file)
                base_2d = np.asarray(matrix).reshape(33, 33)
                line = [file, start_file, label] + matrix.tolist()
                all_lines.append(line)
                for _ in range(n_aug_per_sample):
                    aug_2d = self.augmented_elastic_distortion(base_2d)
                    line = [file, start_file, label] + aug_2d.flatten().tolist()
                    all_lines.append(line)
            print(f"Xong {device}")
            
            if all_lines:
                all_df.append(pd.DataFrame(all_lines, columns=COLS))

        all_data_df = pd.concat(all_df, ignore_index=True)
        all_data_df.to_csv(os.path.join(self.train_folder, "train_data_elastic_distortion.csv"), index=False)
        return all_data_df

    def augmented_elastic_distortion(
        self,
        matrix_2d: np.ndarray,
        alpha: float = 1.0,
        sigma: float = 4.0,
        p_apply: float = 0.7
    ) -> np.ndarray:
        """
        matrix_2d: np.ndarray, shape (33, 33), binary values 0 or 255.

        alpha: displacement strength.
        sigma: smoothness of displacement field.
        p_apply: probability of applying augmentation.

        Returns a binary image with values 0 or 255.
        """

        img = np.asarray(matrix_2d, dtype=np.uint8).reshape(33, 33)

        if random.random() > p_apply:
            return img.copy()

        h, w = img.shape

        # Generate random displacement fields
        dx = np.random.uniform(-1, 1, size=(h, w))
        dy = np.random.uniform(-1, 1, size=(h, w))

        # Smooth the displacement fields
        dx = cv2.GaussianBlur(
            dx.astype(np.float32),
            (0, 0),
            sigmaX=sigma,
            sigmaY=sigma
        )

        dy = cv2.GaussianBlur(
            dy.astype(np.float32),
            (0, 0),
            sigmaX=sigma,
            sigmaY=sigma
        )

        # Normalize displacement fields
        dx = dx / (np.max(np.abs(dx)) + 1e-8) * alpha
        dy = dy / (np.max(np.abs(dy)) + 1e-8) * alpha

        # Original coordinate grid
        x, y = np.meshgrid(
            np.arange(w, dtype=np.float32),
            np.arange(h, dtype=np.float32)
        )

        # Apply displacement
        map_x = x + dx
        map_y = y + dy

        aug = cv2.remap(
            img,
            map_x,
            map_y,
            interpolation=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0
        )

        # Ensure strict binary values
        return np.where(aug >= 128, 255, 0).astype(np.uint8)

    def test_training_data(self):
        """
        Plotting samples from the training data.
        """
        if self.data_augmented == "binary":
            df = pd.read_csv(os.path.join(self.train_folder,"train_data_blur.csv"))
        elif self.data_augmented == "blue":
            df = pd.read_csv(os.path.join(self.train_folder,"train_data_binary.csv"))
        elif self.data_augmented == "random affine":
            df = pd.read_csv(os.path.join(self.train_folder,"train_data_random_affine.csv"))
        elif self.data_augmented == "random rotation":
            df = pd.read_csv(os.path.join(self.train_folder,"train_data_random_rotation.csv"))
        elif self.data_augmented == "elastic distortion":
            df = pd.read_csv(os.path.join(self.train_folder,"train_data_elastic_distortion.csv"))
        for label in range(5):
            filtered_df = df[df["Label"] == label]
            device = device_dict[label]
            line = 101
            matrix = filtered_df.iloc[line, 3:].values
            matrix = 255 - matrix.reshape((33, 33))
            matrix = np.array(matrix, dtype=np.uint8)
            plt.imshow(matrix, cmap="gray", origin="lower")
            plt.title(f"{filtered_df.iloc[line, 0]}")
            plt.show()
            