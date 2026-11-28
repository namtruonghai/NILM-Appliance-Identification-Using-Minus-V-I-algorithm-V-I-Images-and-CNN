
import torch
import torch.nn as nn
import torch.nn.functional as F

"""
This file contains the five CNN architectures developed and evaluated in this research.

CNN_TwoBranch_0 (Model 0) is the baseline model with the lowest complexity.
It does not use any convolutional layers and consists only of Flatten, Linear,
and ReLU layers.

The remaining four architectures (Models 1–4) produce a convolutional layers.
With increase model parameters from 1 to 4 which allow us to see the performance compared to model size.

CNN_General provides a unified interface for all five architectures.
By specifying a model number (0–4), the respective model can be chosen to training, testing and evaluating.
"""


# Model 0: Fully Connected Neural Network (Without Conv2D)
class CNN_TwoBranch_0(nn.Module):
    def __init__(self, num_classes):
        super(CNN_TwoBranch_0, self).__init__()
        # Flatten the 33x33 input image and extract 16 features.
        self.cnn_branch = nn.Sequential(
            nn.Flatten(),
            nn.Linear(33 * 33, 16),
            nn.ReLU()
        )

        # Classification layer:
        # Map the 16 extracted features to the output classes.
        self.classifier = nn.Linear(16, num_classes)

    def forward(self, x_img):
        img_feat = self.cnn_branch(x_img)
        output = self.classifier(img_feat)
        return output


# Model 1: CNN with One Conv2D Layer
class CNN_TwoBranch_1(nn.Module):
    def __init__(self, num_classes):
        super(CNN_TwoBranch_1, self).__init__()

        # Apply one convolutional layer followed by ReLU and pooling.
        self.cnn_branch = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten()
        )

        self.classifier = nn.Linear(8 * 16 * 16, num_classes)

    def forward(self, x_img):
        img_feat = self.cnn_branch(x_img)
        output = self.classifier(img_feat)
        return output


# Model 2: CNN with One Conv2D Layer and an FC Feature Layer
class CNN_TwoBranch_2(nn.Module):
    def __init__(self, num_classes):
        super(CNN_TwoBranch_2, self).__init__()

        # Extract convolutional features and reduce their dimensionality
        # through a fully connected layer with 32 neurons.
        self.cnn_branch = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),

            nn.Linear(8 * 16 * 16, 32),
            nn.ReLU()
        )
        self.classifier = nn.Linear(32, num_classes)

    def forward(self, x_img):
        img_feat = self.cnn_branch(x_img)
        return self.classifier(img_feat)


# Model 3: CNN with Two Conv2D Layers
class CNN_TwoBranch_3(nn.Module):
    def __init__(self, num_classes):
        super(CNN_TwoBranch_3, self).__init__()
        self.cnn_branch = nn.Sequential(
            # First convolutional block: 1 -> 16 channels.
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Second convolutional block: 16 -> 32 channels.
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Flatten(),
            nn.Linear(32 * 8 * 8, 64),
            nn.ReLU()
        )
        self.classifier = nn.Sequential(
            nn.Linear(64, num_classes)
        )

    def forward(self, x_img):
        img_feat = self.cnn_branch(x_img)
        return self.classifier(img_feat)


# Model 4: CNN with Two Conv2D Layers, Dropout and FC Layers
class CNN_TwoBranch_4(nn.Module):
    def __init__(self, num_classes):
        super(CNN_TwoBranch_4, self).__init__()

        # Image feature extraction:
        # Two convolutional blocks extract image features.
        self.cnn_branch = nn.Sequential(
            # First convolutional block: 1 -> 16 channels.
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),  # Output: 16 channels x 16 x 16

            # Second convolutional block: 16 -> 32 channels.
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),  # Output: 32 channels x 8 x 8
        )

        # Fully connected feature extraction:
        self.cnn_fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 8 * 8, 256),
            nn.ReLU(),
        )

        self.img_dropout = nn.Dropout(p=0.3)

        # Classification head:
        # Map the extracted image features to the output classes.
        self.combined_fc = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x_img):
        img_feat = self.cnn_fc(self.cnn_branch(x_img))
        img_feat = self.img_dropout(img_feat)
        out = self.combined_fc(img_feat)
        return out


# General Model: Select and Initialize a CNN Architecture
# This class are used to choose a model for training and testing
class CNN_General(nn.Module):
    def __init__(self, num_classes, model_number):
        super(CNN_General, self).__init__()

        # Dictionary mapping each model number to its architecture.
        model_dict = {
            0: CNN_TwoBranch_0,
            1: CNN_TwoBranch_1,
            2: CNN_TwoBranch_2,
            3: CNN_TwoBranch_3,
            4: CNN_TwoBranch_4,
        }

        # Check whether the requested model number is supported.
        if model_number not in model_dict:
            raise ValueError("model_number must be between 0 and 4")

        # Store the selected architecture number.
        self.model_number = model_number

        # Initialize the selected CNN architecture.
        # The resulting network is stored as a PyTorch submodule.
        self.model = model_dict[model_number](num_classes)

    def forward(self, x_img):
        # Pass the input image through the selected CNN architecture.
        # Returns the predicted class scores (logits).
        return self.model(x_img)

    def get_model_size(self):
        return get_model_size(self.model)

    def get_model_weights(self):
        return self.model.state_dict()


# Calculate Model Parameters and Memory Size
def get_model_size(model):
    # Count all parameters, including both trainable and frozen parameters.
    total_params = sum(
        p.numel() for p in model.parameters()
    )

    trainable_params = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    model_size = sum(
        p.numel() * p.element_size()
        for p in model.parameters()
    ) / (1024 ** 2)

    return {
        "Total Parameters": total_params,
        "Trainable Parameters": trainable_params,
        "Model Size (MiB)": model_size
    }
