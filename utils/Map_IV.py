import pandas as pd
import os
import numpy as np
import matplotlib.pyplot as plt
import sys
from pathlib import Path
sys.path.append("..")
from utils.iv_image import I_V_image_binary, I_V_image_black_white
from scipy.signal import savgol_filter
import librosa
import librosa.display

PROJECT_ROOT = Path.cwd().parent  # src -> I_V_combining
data_dir = "train_test_data/raw_data"
data_dir = PROJECT_ROOT/data_dir

class I_V_data:
    """
    This class is used to plot raw instantaneous current and voltage from raw measured data.
    Parameters:
        file: file name in data folder
        folder: the name of data folder
        point_per_cycle: number of samples per electrical sine cycle
        In: Instantaneous current
        Un: Instantaneous voltage
        Power: Average power measured
    """
    def __init__(self, file, point_per_cycle=20, dir=data_dir):
        self.file = file
        self.folder = dir
        self.point_per_cycle = point_per_cycle
        self.df = pd.read_csv(os.path.join(self.folder, file))
        self.In = self.df["In"].values
        self.Un = self.df["Un"].values
        self.Power = self.df["Power"].values

    def plot_instantaneous_current_voltage(self, start, end=None):
        """
        Plotting instantaneous current and voltage from the raw measured data
        """
        if end is None:
            end = min(len(self.Un), len(self.In))

        x = np.arange(start, end)
        y1 = self.Un[start:end]  # Voltage
        y2 = self.In[start:end]  # Current

        fig, ax1 = plt.subplots()

        # Trục Y bên trái: Voltage
        ax1.plot(x, y1, linestyle='-', color='black', linewidth=1)
        ax1.scatter(x, y1, color='b', s=15, marker='o')
        ax1.set_xlabel('Index')
        ax1.set_ylabel('Voltage (V)', color='b')
        ax1.tick_params(axis='y', labelcolor='b')

        # Trục Y bên phải: Current
        ax2 = ax1.twinx()
        ax2.plot(x, y2, linestyle='-', color='black', linewidth=1)
        ax2.scatter(x, y2, color='r', s=15, marker='o')
        ax2.set_ylabel('Current (A)', color='r')
        ax2.tick_params(axis='y', labelcolor='r')

        plt.title('Instantaneous Voltage and Current')
        fig.tight_layout()
        plt.show()
    
    def plot_Power(self, start, end=None):
        """
        Plotting measured power from raw data
        """
        if end is None:
            end = len(self.Power)
        plt.plot(np.arange(start, end), self.Power[start: end], marker='o', color='b', markersize=2)
        plt.title(f'Công suất from {start} to {end} of {self.file}')
        plt.ylabel('Power (W)')
        plt.xlabel('Index')
        plt.xticks(np.arange(start // 5000 * 5000, end + 1, 5000),rotation=45)
        plt.show()


class MapIV_2:
    def __init__(self, file, point_per_cycle=25, N = 16, num_map = 200, plot = False, num_cycle = 50, data_augmented = False):
        self.file = file
        self.point_per_cycle = point_per_cycle
        self.dir = data_dir
        self.num_map = num_map
        self.df = pd.read_csv(os.path.join(self.dir, file))
        self.In = self.df["In"].values
        self.Un = self.df["Un"].values
        self.Power = self.df["Power"].values
        self.num_cycle = num_cycle
        self.N = N
        self.plot = plot
        self.data_augmented = data_augmented

    def map_U(self, Un):
        """ Map the input signal values to a sinusoidal sequence scaled to the minimum and maximum values of the input. 
        Parameters: 
            Un: Input signal or array used to determine the amplitude range. 
        Returns: np.ndarray: A sinusoidal sequence containing self.num_map points, scaled to the range [Un.min(), Un.max()]. 
        """
        Un_max = Un.max()
        Un_min = Un.min()
        
        num_points = self.num_map  # Tổng số điểm

        phase = np.linspace(np.pi, -np.pi, num_points)

        # Biên độ scale từ sin(x) ∈ [-1, 1] → [Un_min, Un_max]
        amplitude_range = (Un_max - Un_min) / 2
        offset = (Un_max + Un_min) / 2
        u_mapped = offset + amplitude_range * np.sin(phase)

        return u_mapped

    def rearange_IV(self, In, Un):
        """ Sort the input-current (I) and input-voltage (U) pairs into three segments based on the local trend
        and sign of the voltage.
        The main purpose of this function is to combine many electrical cycles of the measured signal
        The segments are ordered as follows:
        - Segment 1: Increasing or turning-point voltage conditions with positive voltage, sorted in ascending voltage order.
        - Segment 2: Strictly decreasing voltage, sorted in descending voltage order
        - Segment 3: Increasing or turning-point voltage conditions with negative voltage, sorted in ascending voltage order.
        The segment are ordered to go from 0==>A==>-A==>0
        Parameters: 
            In: Input current array. 
            Un: Input voltage array corresponding to In. 
        Returns: tuple: Instantaneous voltage, current reordered according to the three segments, 
        preserving the correspondence between current and voltage values. """
        seg_1 = []
        seg_2 = []
        seg_3 = []
        N = len(In)
        for i in range(len(In)):
            Un1, Un2, Un3 = Un[(i-1)%N], Un[i], Un[(i+1)%N]
            if (Un3 > Un2 and Un2 > Un1) or (Un3 < Un2 and Un2 > Un1) or (Un3 > Un2 and Un2 < Un1):
                if Un2 > 0:
                    seg_1.append((In[i], Un[i]))
                if Un2 < 0:
                    seg_3.append((In[i], Un[i]))
            elif Un3 < Un2 and Un2 < Un1:
                seg_2.append((In[i], Un[i]))
        seg_1.sort(key=lambda x: x[1])
        seg_2.sort(key=lambda x: x[1], reverse=True)
        seg_3.sort(key=lambda x: x[1])
        In = np.concatenate([
            np.array(seg_1)[:, 0],
            np.array(seg_2)[:, 0],
            np.array(seg_3)[:, 0]
        ])
        Un = np.concatenate([
            np.array(seg_1)[:, 1], 
            np.array(seg_2)[:, 1], 
            np.array(seg_3)[:, 1]
        ])
        return In, Un

    def rearange_I(self, In, Un):
        """
        Rearrange the current and voltage arrays so that the sequence
        starts at a negative-to-positive instantaneous.
        The main purpose is that make sure the first signal is the right phase.
        Parameters:
            In: Input current array.
            Un: Input voltage array corresponding to In.

        Returns:
            Instantaneous current-voltage reordered from the detected
                voltage transition, with the first element repeated
                at the end to form a closed sequence.
        """
        for i in range(len(In)):
            if i+1 == len(In):
                if Un[i] < 0 and Un[0] > 0:
                    idx = i
                    break
            elif Un[i] < 0 and Un[i+1] > 0:
                idx = i
                break

        In = np.concatenate((In[idx:], In[:idx]))
        Un = np.concatenate((Un[idx:], Un[:idx]))
        In = np.append(In, In[0])
        Un = np.append(Un, Un[0])
        return In, Un

    def smooth_vi(self, In, Un, window_size=None, polyorder=2):
        """
        Smoothing the voltage current curve to reduce the effect of noise using savgol_filter.
        """
        In = np.array(In)
        Un = np.array(Un)
        
        if window_size is None:
            window_size = min(51, len(In) // 10 * 2 + 1)

        current_smoothed = savgol_filter(In, window_size, polyorder)
        voltage_smoothed = savgol_filter(Un, window_size, polyorder)
        
        return np.array(current_smoothed), np.array(voltage_smoothed)

    def map_In_Un(self, In1, In2, Un1, Un2, Un_map):
        """Linearly interpolate the voltage at the required position """
        In_map = In1 + (In2 - In1) * (Un_map - Un1) / (Un2 - Un1)
        return In_map

    def map_I(self, In, Un, Un_mapped):
        """
        Interpolate the current signal based on the voltage signal
        """
        N = len(Un)
        idx = 0
        In_mapped = []
        for i in range(len(Un_mapped)):
            while True:
                if i <= np.argmax(Un_mapped):
                    I1, I2 = In[idx], In[(idx+1)%N]
                    U1, U2 = Un[idx], Un[(idx+1)%N]
                    if Un_mapped[i] >= U1 and Un_mapped[i] <= U2:
                        
                        In_mapped.append(self.map_In_Un(In1=I1, In2=I2, Un1=U1, Un2=U2, Un_map=Un_mapped[i]))
                        break
                    else:
                        idx = (idx + 1) % N
                elif i <= np.argmin(Un_mapped):
                    I1, I2 = In[idx], In[(idx+1)%N]
                    U1, U2 = Un[idx], Un[(idx+1)%N]
                    if Un_mapped[i] <= U1 and Un_mapped[i] >= U2:
                        In_mapped.append(self.map_In_Un(In1=I1, In2=I2, Un1=U1, Un2=U2, Un_map=Un_mapped[i]))
                        break
                    else:
                        idx = (idx + 1) % N
                else:
                    I1, I2 = In[idx], In[(idx+1)%N]
                    U1, U2 = Un[idx], Un[(idx+1)%N]
                    if Un_mapped[i] >= U1 and Un_mapped[i] <= U2:
                        In_mapped.append(self.map_In_Un(In1=I1, In2=I2, Un1=U1, Un2=U2, Un_map=Un_mapped[i]))
                        break
                    else:
                        idx = (idx + 1) % N
        return In_mapped

    def IV_mapped(self, In, Un, start):
        if self.plot == True:
            plt.scatter(Un, In, linestyle='-', color='red', s = 30)
            plt.title(f'Raw V-I trajectory')
            plt.ylabel('Current (Ampe)')
            plt.xlabel('Voltage (V)')
            plt.show()
        In, Un = self.rearange_IV(In = In, Un = Un) # Combine many electical cycles ==> 1 cycle
        I_or, U_or = In, Un
        if self.plot == True:
            plt.scatter(Un, In, linestyle='-', color='blue', s = 12)
            plt.title(f'V-I trajectory')
            plt.ylabel('Current (Ampe)')
            plt.xlabel('Voltage (V)')
            plt.show()
        In, Un = self.smooth_vi(Un = Un, In = In) #  Smooth the curve using the filter
        In, Un = self.rearange_I(In = In, Un = Un) # Rearange the curve so that the first sample start at the right phase
        if self.plot == True:
            plt.scatter(Un, In, linestyle='-', color='b', s = 12)
            plt.title(f'V-I trajectory at {start} after smoothing {self.file}')
            plt.ylabel('Current (Ampe)')
            plt.xlabel('Voltage (V)')
            plt.show()
        Un_mapped = self.map_U(Un) # Create an instantaneous voltage list with the voltage amplitude of the dataset
        # All the sample in the required phase
        In_mapped = self.map_I(In = In, Un = Un, Un_mapped = Un_mapped)
        # interpolate the signal based on the list of mapped voltage
        if self.plot == True:
            plt.scatter(Un_mapped, In_mapped, color='red', s = 12)
            plt.title(f'V-I trajectory at {start} after mapping {self.file}')
            plt.ylabel('Current (Ampe)')
            plt.xlabel('Voltage (V)')
            plt.show()
        return In_mapped, Un_mapped, I_or, U_or
    
    def Power_mean(self, start):
        """
        Calculate average Power
        """
        segment = np.array(self.Power[start : start + self.point_per_cycle * self.num_cycle])
        mean_val = np.mean(segment)
        abs_diff = np.abs(segment - mean_val)

        # Sắp xếp theo độ lệch và lấy 80% giá trị gần trung bình nhất
        keep_count = int(len(segment) * 0.8)
        sorted_indices = np.argsort(abs_diff)
        filtered_segment = segment[sorted_indices[:keep_count]]

        Power_mean = np.mean(filtered_segment)
        return Power_mean

    def return_IV_mapped(self, start):
        """
        Return the signal after calculating the mapped signal and average Power
        """
        In1 = self.In[start:start+self.point_per_cycle * self.num_cycle]
        Un1 = self.Un[start:start+self.point_per_cycle * self.num_cycle]
        Power_mean = self.Power_mean(start = start)

        In_mapped, Un_mapped, _, _ = self.IV_mapped(In = In1, Un = Un1, start = start)
        return In_mapped, Un_mapped, Power_mean

    def return_IV_image(self, start, plot = False):
        In_mapped, Un_mapped, Power_mean = self.return_IV_mapped(start = start)
        matrix = self.flip_I_V(In=In_mapped, Un=Un_mapped)
        if plot:
            matrix = 255 - matrix.reshape((2*self.N + 1, 2*self.N + 1))
            matrix = np.array(matrix, dtype=np.uint8)
            plt.imshow(matrix, cmap="gray", origin="lower")
            plt.title(f"{self.file}")
            plt.show()
        return matrix, Power_mean

    def flip_I_V(self, In, Un):
        In = np.array(In)
        Un = np.array(Un)
        min_index = np.argmin(Un)
        if In[min_index] > 0:
            In = -In
        if self.data_augmented:
            matrix = I_V_image_black_white(In=In, Un=Un, N=self.N)
        else:
            matrix = I_V_image_binary(In=In, Un=Un, N=self.N)
        upper_matrix = np.sum(matrix[16:34, :])
        lower_matrix = np.sum(matrix[:16, :])
        if lower_matrix > upper_matrix:
            matrix = np.flip(matrix, axis=(0, 1))
        return matrix.flatten()