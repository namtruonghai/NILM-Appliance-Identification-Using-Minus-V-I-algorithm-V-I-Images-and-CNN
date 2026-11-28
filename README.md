<<<<<<< HEAD
NILM Appliance Identification Using Minus V-I algorithm, V-I Images and CNN
# 1. Project Overview
# This project implements an appliance identification system based on Non-Intrusive Load Monitoring (NILM).

# There are over all 5 step in the whole system:
=======
NILM Appliance Identification Using Minus V-I Algorithm, V-I Images, and CNN
# 1. Project Overview
# This project implements an appliance identification system based on Non-Intrusive Load Monitoring (NILM).

# There are overall 5 steps in the whole system:
>>>>>>> 83a7b172e43a0e2820156c69f571dc3321435a82
Step 1: Measuring the raw data
In train_test_data/raw_data
    There are 26 data files.
        Each data file contains electrical parameters measured from household appliances operating simultaneously.
        There are 4 electrical power measured with RMS (Root Mean Square) Current, RMS Voltage, Instantaneous Current, Instantaneous voltage.
        There are 5 household appliances measured, including a fan, fridge, fruit juicer, hair dryer, and computer charger.
    There are 5 files named event_no. These files are used to make the test set where each device is operating alone.
    There are two info files named data_info.csv for the train file and the test file.
        These files are used to mark the beginning index of a segment.
        Each segment is used to make training and testing data points and to create the training and testing sets.
<<<<<<< HEAD

Step 2: Event Detection
    Detecting irregular changes in measured power (event). The power are calculated by using RMS Current*RMS Voltage from the data file.

=======
Step 2: Event Detection
    Detecting irregular changes in measured power (event). The power are calculated by using RMS Current*RMS Voltage from the data file.
>>>>>>> 83a7b172e43a0e2820156c69f571dc3321435a82
Step 3: Feature extraction
    From Event detection, detecting time index used for extracting segment of data before and after an event.
    Then the segments are used for preprocessing and interpolation, rearranging data points.
    Then, perform a subtraction operation between two segments to get the IV image of the appliance that caused the event.
<<<<<<< HEAD

Step 4: Input into machine Learning models
    Used machine learning models with the V-I image as input to predict which device the V-I image belongs to.

=======
Step 4: Input into machine Learning models
    Used machine learning models with the V-I image as input to predict which device the V-I image belongs to.
>>>>>>> 83a7b172e43a0e2820156c69f571dc3321435a82
Step 5: Data augmentation
    From the training data, use various data augmentation techniques to increase the training data to improve performance on the test data.


# This project aims to achieve three objectives:

1. Real-World NILM Dataset Collection: Collect a real-world NILM dataset using a low-cost measurement system with low sampling rates and limited measurement accuracy. The dataset aims to represent practical residential measurement conditions, including sensor noise, measurement errors, and interference from simultaneously operating appliances.

2. Robust V–I Trajectory Extraction and Load Identification: Develop a V–I trajectory-based feature extraction algorithm and load identification model that can operate effectively with low-sampling-rate and noisy measurements, without requiring voltage and current samples at the same phase angle before and after an appliance event.

3. V–I Trajectory Data Augmentation: Develop and evaluate three data augmentation methods to transform clean V–I trajectories into realistic distorted representations caused by low sampling rates, measurement inaccuracies, and noise. These methods aim to improve the robustness and generalization performance of low-complexity CNN models when applied to unseen real-world measurements.

<<<<<<< HEAD

# This project aim to do three objectives:

1. Real-World NILM Dataset Collection: Collect a real-world NILM dataset using a low-cost measurement system with low sampling rates and limited measurement accuracy. The dataset aims to represent practical residential measurement conditions, including sensor noise, measurement errors, and interference from simultaneously operating appliances.

2. Robust V–I Trajectory Extraction and Load Identification: Develop a V–I trajectory-based feature extraction algorithm and load identification model that can operate effectively with low-sampling-rate and noisy measurements, without requiring voltage and current samples at the same phase angle before and after an appliance event.

3. V–I Trajectory Data Augmentation: Develop and evaluate three data augmentation methods to transform clean V–I trajectories into realistic distorted representations caused by low sampling rates, measurement inaccuracies, and noise. These methods aim to improve the robustness and generalization performance of low-complexity CNN models when applied to unseen real-world measurements.

# 2. Project structure
Project/
│
├── data/ (Containing general raw data)
│   └── raw data (raw testing, training data and data info files)
│   └── train (Training data after preprocessing)
│   └── test (Testing data after preprocessing)
│
# ── models_code/ (Traning script)
#   ├── CNN_train.ipynb (Training code)
#   └── CNN_test.ipynb (Testing script, Validation script)
│
├── models/ (Models file for testing data)
│
├── src/
#   ├── data_creator.py Preprocessing dataset (Create training, testing dataset, perform augmentation on training data)
│   ├── Map_IV2.ipynb (Code to check result of MAP_IV module)
│   ├── Test_Full_system.ipynb (Check the result of full system)
│   └── Train_test_file_create.ipynb (Create training, augmented traning file and testing file)
│
# ─ utils/ (V–I Trajectory Extraction algorithm)
│   ├── Event Detection/ (Event Detection module)
│   │   ├─── EventDetection.py
│   │   ├─── EventDetectionMLZL.py
│   │   └─── EventDetectionWAMMA.py
#   ├── CNN_model.py (Neural Network Implementation)
#   ├── Full_system.py (Combine all modules: Event Detection, Map_IV, Minus algorithm, image conversion) Experimental Workflow 
│   ├── IV_equation.py (V-I minus algorithm module)
│   ├── iv_image.py (V-I image conversion module)
│   └── Map_IV.py (Preprocessing module)
│
# ── Requirement.txt (Requirement to run the code)
# ── README.md (Read me file, instructions)

=======
# Project structure
Project/
│
├── models/
│   └── [Trained model checkpoints]
│
├── utils/
│   ├── IV_equation.py
│   └── CNN_model.py
│
├── dataset/
│   └── [Dataset files]
│
├── main.py
├── train.py
└── README.md
>>>>>>> 83a7b172e43a0e2820156c69f571dc3321435a82
