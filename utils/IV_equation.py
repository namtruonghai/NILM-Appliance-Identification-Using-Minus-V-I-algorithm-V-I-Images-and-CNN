import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import sys
sys.path.append("..")
from utils.iv_image import I_V_image_binary, I_V_image_black_white
from utils.Map_IV import MapIV_2
from scipy.signal import savgol_filter

class MinusIV:
    """
    V-I image minus algorithm module.
    Using two normalized interpolated data from MapIV module then applying minus algorithm on both data to perform the algorithm.
    """
    def __init__(self, file, N = 16, num_map = 200, plot = False, num_cycle = 20, data_augmented = False):
        self.file = file
        self.N = N
        self.num_map = num_map
        self.mapiv = MapIV_2(file, num_map=self.num_map, num_cycle=num_cycle, data_augmented=data_augmented)
        self.plot = plot
        self.data_augmented = data_augmented

    def IV_minus_plot(self, start_file_minuend, start_file_subtrahend):
        """
        Plotting Voltage Current signal after applying minus plot
        """
        In_mapped_minuend, Un_mapped_minuend, Power_minuend = self.mapiv.return_IV_mapped(start_file_minuend)
        In_mapped_subtrahend, Un_mapped_subtrahend, Power_subtrahend = self.mapiv.return_IV_mapped(start_file_subtrahend)
        
        In_minus = np.array(In_mapped_minuend) - np.array(In_mapped_subtrahend)
        Un_minus = (np.array(Un_mapped_minuend) + np.array(Un_mapped_subtrahend)) / 2
        
        if self.plot:
            plt.scatter(Un_minus, In_minus, linestyle='-', color='g')
            plt.title(f'V-I trajectory (subtraction result)')
            plt.ylabel('current (A)')
            plt.xlabel('Voltage (V)')
            plt.show()

    def IV_minus_img(self, start_file_minuend, start_file_subtrahend):
        """
        Applying image after using voltage-current minus algorithm
        """
        In_mapped_minuend, Un_mapped_minuend, Power_minuend = self.mapiv.return_IV_mapped(start_file_minuend)
        In_mapped_subtrahend, Un_mapped_subtrahend, Power_subtrahend = self.mapiv.return_IV_mapped(start_file_subtrahend)

        In_minus = np.array(In_mapped_minuend) - np.array(In_mapped_subtrahend)
        Un_minus = (np.array(Un_mapped_minuend) + np.array(Un_mapped_subtrahend)) / 2
        In_minus, Un_minus = self.smooth_vi(In_minus, Un_minus)
        matrix_minus = self.flip_I_V(In = In_minus, Un = Un_minus)
        
        delta_Power = np.abs(Power_minuend - Power_subtrahend)
        
        if self.plot:
            In_minuend, Un_minuend, _ = self.mapiv.return_IV_mapped(start_file_minuend)
            plt.scatter(Un_minuend, In_minuend, color='red', s = 12)
            plt.title(f'V-I minuend trajectory')
            plt.ylabel('Current (A)')
            plt.xlabel('Voltage (V)')
            plt.show()
            In_subtrahend, Un_subtrahend, _ = self.mapiv.return_IV_mapped(start_file_subtrahend)
            plt.scatter(Un_subtrahend, In_subtrahend, color='red', s = 12)
            plt.title(f'V-I subtrahend trajectory')
            plt.ylabel('Current (A)')
            plt.xlabel('Voltage (V)')
            plt.show()
            plt.scatter(Un_minus, In_minus, color='red', s = 12)
            plt.title(f'Result V-I trajectory of the algorithm')
            plt.ylabel('Current (A)')
            plt.xlabel('Voltage (V)')
            plt.show()

        return matrix_minus.flatten(), delta_Power
    
    def smooth_vi(self, In, Un, window_size=None, polyorder=2):
        In = np.array(In)
        Un = np.array(Un)
        
        if window_size is None:
            window_size = min(51, len(In) // 10 * 2 + 1)

        current_smoothed = savgol_filter(In, window_size, polyorder)
        voltage_smoothed = savgol_filter(Un, window_size, polyorder)
        
        return np.array(current_smoothed), np.array(voltage_smoothed)

    def flip_I_V(self, In, Un):
        """
        Flipping V-I image to match to direction of the training set
        Input:
            In, Un: Instantaneous Current and Voltage
        Output:
            V-I image matrix flatten: ndarray
        """
        In = np.array(In)
        Un = np.array(Un)
        min_index = np.argmin(Un)
        if In[min_index] > 0:
            In = -In
        if self.data_augmented:
            matrix = I_V_image_black_white(In=In, Un=Un, N=self.N)
        else:
            matrix = I_V_image_binary(In=In, Un=Un, N=self.N)
        upper_matrix = np.sum(matrix[16:33, :])
        lower_matrix = np.sum(matrix[:16, :])
        if lower_matrix > upper_matrix:
            matrix = np.flip(matrix, axis=(0, 1))
        return matrix

        

                
