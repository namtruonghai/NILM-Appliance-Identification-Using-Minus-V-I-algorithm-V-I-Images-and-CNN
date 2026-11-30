NILM Appliance Identification Using Minus V-I algorithm, V-I Images and CNN
# 1. Project Overview
# This project implements an appliance identification system based on Non-Intrusive Load Monitoring (NILM).

## There are over all 5 step in the whole system:

<p align="center">
  <img src="image/pipeline.png" width="800">
</p>

```text
Step 1: Measuring the raw data
    Raw data - Testing data
        There are 26 data files.
            Each data file contains electrical parameters measured from household appliances operating simultaneously.
            There are 4 electrical power measured with RMS (Root Mean Square) Current, RMS Voltage, Instantaneous Current, Instantaneous voltage.
            There are 5 household appliances measured, including a fan, fridge, fruit juicer, hair dryer, and computer charger.
    Raw data - Training data
        There are 5 files named event_no. These files are used to make the test set where each device is operating alone.
    Info files
        There are two info files named data_info.csv for the train file and the test file.
            These files are used to mark the beginning index of a segment.
            Each segment is used to make training and testing data points and to create the training and testing sets.

Step 2: Event Detection module
    Detecting irregular changes in measured power (event). 
    The power are calculated by using RMS Current*RMS Voltage from the data file.

Step 3: Feature extraction
    From Event detection, detecting time index used for extracting segment from data before and after an event (abrupt change in power).
    Then the segments are used for preprocessing including normalization, interpolation, rearranging data points.
    Then, perform a subtraction operation between two segments to get the V-I trajectory of the appliance that caused the event.
    Convert V-I trajectory into V-I image

Step 4: Input into machine Learning models
    Used machine learning models with the V-I image as input to predict which device the V-I image belongs to.

Step 5: Data augmentation
    From the training data, use various data augmentation techniques to increase the training data to improve performance on the test data.
```

# This project aims to achieve three objectives:

1. Real-World NILM Dataset Collection: Collect a real-world NILM dataset using a low-cost measurement system with low sampling rates and limited measurement accuracy. The dataset aims to represent practical residential measurement conditions, including sensor noise, measurement errors, and interference from simultaneously operating appliances.

2. Robust V–I Trajectory Extraction and Load Identification: Develop a V–I trajectory-based feature extraction algorithm and load identification model that can operate effectively with low-sampling-rate and noisy measurements, without requiring voltage and current samples at the same phase angle before and after an appliance event.

3. V–I Trajectory Data Augmentation: Develop and evaluate three data augmentation methods to transform clean V–I trajectories into realistic distorted representations caused by low sampling rates, measurement inaccuracies, and noise. These methods aim to improve the robustness and generalization performance of low-complexity CNN models when applied to unseen real-world measurements. There are total of three augmentation method apply on training dataset. There are 5 CNN architectures deployed with increase in number of parameters and complexity.

# 2. Project structure
## Project Structure

```text
Project/
│
├── data/
│   ├── raw data                    (Raw data meassured from 5 household appliances)
│   ├── test                        (Testing dataset)
│   └── train                       (Training dataset)
│
├── image/                          (image file for README.md)
├── model_code/
│   ├── CNN_train.ipynb             (Training script)
│   └── CNN_test.ipynb              (Testing script, Valiidation script)
│
├── models/                         (Models file for testing data)
│
├── src/
│   ├── data_creator.py             Preprocessing dataset (Create training, testing dataset, perform augmentation on training dataset)
│   ├── Map_IV2.ipynb               (Code to check result of MAP_IV module)
│   ├── Test_Full_system.ipynb      (Check the result of full system)
│   └── Train_test_file_create.ipynb (Create training, augmented traning dataset and testing dataset)
│
├── utils/                          (V–I Trajectory Extraction algorithm)
│   ├── Event Detection/            (Event Detection module)
│   ├── CNN_model.py                (Neural Network Implementation)
│   ├── Full_system.py              (Combine all modules: Event Detection, Map_IV, Minus algorithm, image conversion) Experimental Workflow
│   ├── IV_equation.py              (V-I minus algorithm module)
│   ├── iv_image.py                 (V-I image conversion module)
│   └── Map_IV.py                   (Preprocessing module)
│
├── Requirement.txt                 (Requirement to run the code)
└── README.md                       (Read me file, instructions)
```
# 3. Running instructions
```text
1. Real-World NILM Dataset Collection: 
    data/raw_data                       (Measured raw data) 
2. Robust V–I Trajectory Extraction and Load Identification: 
    src/Test_Full_system.ipynb          (Running code)
3. V–I Trajectory Data Augmentation: 
    src/data_creator.py                 (source code)
    Train_test_file_create.ipynb        (Running code)
4. Training, Testing models: 
    model_code/CNN_train.ipynb          (Training script)
    model_code/CNN_test.ipynb           (Testing script, Evaluation)
    utils/CNN_models.py                 (Model architecture)
```

# 4. Requirement
```text
pip install -r requirements.txt
```

# 5. Model Architectures
```text
Five CNN architectures are developed and evaluated in this research.
Model
Description
Model 0         Baseline model without convolutional layers
Model 1         CNN with one convolutional layer
Model 2         CNN with one convolutional layer and a fully connected feature layer
Model 3         CNN with two convolutional layers
Model 4         More complex CNN with two convolutional layers and additional fully connected layers
The architectures are implemented in utils/CNN_model.py.
```

# 6. Data Augmentation
```text
Several data augmentation techniques are investigated to improve model generalization:
Random Affine Transformation
Random Rotation
Elastic Distortion

The augmented datasets are used to train and evaluate the CNN models.
```

# 7. Appliance measured
```text
The classification system supports the following appliance labels:
Appliance   Label
0           Fan
1           Fridge
2           Fruit Juicer
3           Hair Dryer
4           Computer Charger
```

