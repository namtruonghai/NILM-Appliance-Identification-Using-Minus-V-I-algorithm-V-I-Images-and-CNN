import pandas as pd
import numpy as np
import os
from .Utilis.EventDectection.QUAN import WAMMA
from .Utilis.EventDectection.KalmanFilter import KalmanFilter

def calc_prms(U: np.ndarray, I: np.ndarray) -> float:
    return np.mean(abs(U * I))

def plt_event_window(power_array, sampling_rate, start_idx, end_idx, idx):
    import matplotlib.pyplot as plt
    time = np.arange(len(power_array)) / sampling_rate

    plt.figure(figsize=(12, 4))
    plt.plot(time, power_array, color='black', label='Power')

    plt.axvline(x=start_idx / sampling_rate, color='orange', linestyle='--', label='Window Start')
    plt.axvline(x=end_idx / sampling_rate, color='orange', linestyle='--', label='Window End')
    plt.fill_between(time[start_idx:end_idx], power_array[start_idx:end_idx], color='orange', alpha=0.2)

    plt.axvline(x=idx / sampling_rate, color='red', linestyle='--', label='Event Detected')
    plt.title(f"Power with Event Window at idx={idx}")
    plt.xlabel("Time (s)")
    plt.ylabel("Power (W)")
    plt.ylim(bottom=power_array.min())  # ✅ chỉ hiển thị từ giá trị nhỏ nhất
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

class EventDetectionWAMMA:
    def __init__(self,csv_path):
        self.csv_path = csv_path
        df = pd.read_csv(csv_path)
        self.Power = df["Power"].values
        self.I_raw = df["In"].values
        self.U_raw = df["Un"].values
        self.data_len = len(self.I_raw)

        self.SAMPLING_RATE = 1000 
        self.SAMPLE_PER_IMAGE = 500
        # -----------Tham số bộ phát hiện sự kiện------------------------------
        self.EVENT_SAMPLING_RATE = 100   # Tần số lấy mẫu cho bộ phát hiện sự kiện
        self.WAMMA_WINDOW_SEC = 4        # Cửa sổ wamma
        self.WAMMA_EDGE_SEC = 1        # Biên wamma
        self.WAMMA_P_THRE = 10           # P giới hạn phát hiện sự kiện cho cửa sổ WAMMA
        self.WAMMA_R_THRE = 1            # R giới hạn phát hiện sự kiện cho WAMMA, càng bé càng nhạy với nhiễu
        self.P_EVENT_BUFFER = []                                 # Mảng lưu giá trị tính trung bình cho bộ phát hiện sự kiên
        self.P_EVENT_BUFFER_LEN = self.SAMPLING_RATE // self.EVENT_SAMPLING_RATE
        #--------------- Tham số loại event giả-------------------
        self.EVENT_TIME_LIMIT_COMMMON = 5
        self.delta_P_threshold = 20
        self.last_event_time = - 1
        self.KALMAN_Q = 0.01
        self.KALMAN_R = 100
        self.kalman = KalmanFilter(self.KALMAN_Q, self.KALMAN_R, self.Power[0], 1)
        # Khởi tạo bộ phát hiện sự kiện
        self.wamma = WAMMA(int(self.WAMMA_WINDOW_SEC * self.EVENT_SAMPLING_RATE),
                           int(self.WAMMA_EDGE_SEC * self.EVENT_SAMPLING_RATE),
                           self.WAMMA_P_THRE,  self.WAMMA_R_THRE)
        
    def run(self,plot = False, return_data = False, get_label = None, filter_kalman = True):
        event_data=[]
        for idx in range(self.data_len):
            i = self.I_raw[idx]
            u = self.U_raw[idx]
            p = abs(i * u)
            self.P_EVENT_BUFFER.append(p)

            if len(self.P_EVENT_BUFFER) == self.P_EVENT_BUFFER_LEN:
                if filter_kalman == True:
                    P_mean = np.mean(self.P_EVENT_BUFFER)
                    filtered_signal = self.kalman.update(P_mean)
                    event = self.wamma.update(filtered_signal)
                else:
                    event = self.wamma.update(np.mean(self.P_EVENT_BUFFER))
                winDuration = self.wamma.last_winSize / self.EVENT_SAMPLING_RATE
                self.P_EVENT_BUFFER = []

                if event != 0:
                    FWD_SEC = 5        
                    BWD_SEC = winDuration + 3             
                    base = idx
                    start1 = base - int(BWD_SEC * self.SAMPLING_RATE)
                    start2 = base + int(FWD_SEC * self.SAMPLING_RATE)

                    if start2 > 0 and start2 + self.SAMPLE_PER_IMAGE < self.data_len and start1 > 0:
                        P_Mean_2 = calc_prms(self.U_raw[start2 : start2 + self.SAMPLE_PER_IMAGE],self.I_raw[start2 : start2 + self.SAMPLE_PER_IMAGE])
                        P_Mean_1 = calc_prms(self.U_raw[start1 : start1 + self.SAMPLE_PER_IMAGE],self.I_raw[start1 : start1 + self.SAMPLE_PER_IMAGE])
                        delta_P = abs(P_Mean_2-P_Mean_1)
                        if delta_P >= self.delta_P_threshold:
                            label, confidence, system = get_label(start1,start2)
                            if label == "null" or label is None:
                                continue

                            # --- Kiểm tra thời gian giới hạn ---
                            delta_time = (idx - self.last_event_time) / self.SAMPLING_RATE
                            accept_event = True

                            if self.last_event_time >= 0:  # phải có event trước mới so sánh được
                                # 0. Event quá gần nhau
                                if delta_time <= self.EVENT_TIME_LIMIT_COMMMON:
                                    accept_event = False
                                    #print("fake event")
                            # Nếu event thật
                            if accept_event:
                                self.last_event_time = idx
                                if plot:
                                    plt_event_window(self.Power,self.SAMPLING_RATE,start1,start2,base)
                                if return_data:
                                    event_data.append({
                                        "file": os.path.basename(self.csv_path).split('.')[0],
                                        "label": label,
                                        "confidence": confidence,
                                        "start1": start1,
                                        "start2": start2
                                    })
        if return_data:
            return event_data