import pandas as pd
import numpy as np
import os
from .Utilis.EventDectection.QUAN import QuanDetector
import matplotlib.pyplot as plt
from pathlib import Path

def calc_prms(U: np.ndarray, I: np.ndarray) -> float:
    return np.mean(abs(U * I))

def plt_event_window_1(power_array, sampling_rate, start_idx, end_idx, idx, bwd_sec):

    time = np.arange(len(power_array)) / sampling_rate

    plt.plot(time, power_array, color='black', label='Power')

    plt.axvline(x=start_idx / sampling_rate, color='orange', linestyle='--', label='Window Start1')
    plt.axvline(x=(start_idx+bwd_sec*1000) / sampling_rate, color='blue', linestyle='--', label='Window Start')
    plt.axvline(x=end_idx / sampling_rate, color='orange', linestyle='--', label='Window End')
    plt.fill_between(time[start_idx:end_idx], power_array[start_idx:end_idx], color='orange', alpha=0.2)

    plt.axvline(x=idx / sampling_rate, color='red', linestyle='--', label='Event Detected')
    plt.title(f"Power with Event Window at idx={idx}")
    plt.xlabel("Time (s)")
    plt.ylabel("Power (W)")
    plt.xlim(((start_idx - 10000)/sampling_rate if start_idx > 10000 else 0, (end_idx + 20000)/sampling_rate))
    plt.ylim((np.min(power_array[start_idx:end_idx]) - 50 if np.min(power_array[start_idx:end_idx]) > 50 else 0, np.max(power_array[start_idx:end_idx]) + 50))
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

def plt_event_window_2(power_array, sampling_rate, start_idx, end_idx, idx):
    time = np.arange(len(power_array)) / sampling_rate

    plt.figure(figsize=(12, 4))
    plt.plot(time, power_array, color='black', label='Power')

    plt.axvline(x=start_idx / sampling_rate, color='orange', linestyle='--', label='Window Start1')
    plt.axvline(x=(start_idx+6000) / sampling_rate, color='blue', linestyle='--', label='Window Start')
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

class EventDetection:
    def __init__(self,csv_path):
        self.csv_path = csv_path
        df = pd.read_csv(csv_path)
        self.Power = df["Power"].values
        self.I_raw = df["In"].values
        self.U_raw = df["Un"].values
        self.data_len = len(self.I_raw)

        self.SAMPLING_RATE = 1000 
        self.SAMPLE_PER_IMAGE = 500
        # -----------Event detector parameters------------------------------
        self.EVENT_SAMPLING_RATE = 100   # Sampling rate for the event detector
        self.WAMMA_WINDOW_SEC = 4        # WAMMA window
        self.WAMMA_EDGE_SEC = 1        # WAMMA edge
        self.LOW_DEC_HZ = 1              # Frequency of the low-frequency event detector
        self.LOW_DEC_WINDOW_SEC = 6      # Window of the low-frequency detector
        self.WAMMA_P_THRE = 30           # P threshold for event detection in the WAMMA window
        self.WAMMA_R_THRE = 1            # R threshold for event detection in WAMMA; the smaller, the more sensitive to noise
        self.LOW_DEC_THRE = 20           # P threshold for event detection in the low-frequency detection window
        self.KALMAN_Q = 0.01             # Q of the Kalman filter
        self.KALMAN_R = 100              # R of the Kalman filter
        self.EVENT_TIME_LIMIT_COMMMON = 5
        self.P_EVENT_BUFFER = []                                 # Buffer storing values to be averaged for the event detector
        self.P_EVENT_BUFFER_LEN = self.SAMPLING_RATE // self.EVENT_SAMPLING_RATE
        #--------------- Fake event rejection parameters-------------------
        self.EVENT_TYPE_LIMITS = {
            0: 8,   # WAMMA
            1: 14    # LowDec
        }
        self.EVENT_WAMMA_2_LOWDEC_LIMITS = 18 # If the previous event was WAMMA, time limit for a LowDec event
        self.EVENT_LOWDEC_2_WAMMA_LIMITS = 12 # If the previous event was LowDec, time limit for a WAMMA event
        self.last_event_time = -1
        self.last_event_type = -1
        self.last_label = "null"
        self.last_event_P_Mean = 0
        self.delta_P_threshold = 20

        # Initialize the event detector
        self.quan = QuanDetector(event_sampling_rate = self.EVENT_SAMPLING_RATE,
                            wamma_window_sec = self.WAMMA_WINDOW_SEC,
                            wamma_edge_sec= self.WAMMA_EDGE_SEC,
                            low_dec_sampling_rate = self.LOW_DEC_HZ,
                            low_dec_window_sec = self.LOW_DEC_WINDOW_SEC,
                            wamma_p_threshold = self.WAMMA_P_THRE,
                            wamma_r_threshold = self.WAMMA_R_THRE,
                            low_dec_threshold = self.LOW_DEC_THRE,
                            init_power= self.Power[0], 
                            kalman_Q = self.KALMAN_Q,kalman_R = self.KALMAN_R)
        
    def run(self,plot = 0,return_data = False,get_label = None, fwd_sec=5, bwd_sec=3):
        event_data = []
        for idx in range(self.data_len):
            i = self.I_raw[idx]
            u = self.U_raw[idx]
            p = np.abs(u*i)
            self.P_EVENT_BUFFER.append(p)

            if len(self.P_EVENT_BUFFER) == self.P_EVENT_BUFFER_LEN:
                event, winDuration, eventType = self.quan.update(np.mean(self.P_EVENT_BUFFER))
                self.P_EVENT_BUFFER = []

                if event != 0:
                    BWD_SEC = winDuration + bwd_sec
                    FWD_SEC = fwd_sec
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

                            # --- check timing constraint to avoid fake event ---
                            delta_time = (idx - self.last_event_time) / self.SAMPLING_RATE
                            accept_event = True

                            if self.last_event_time >= 0:  # 
                                if delta_time <= self.EVENT_TIME_LIMIT_COMMMON:
                                    accept_event = False
                                # Checking because an appliance can not be turned on for 2 times                                
                                if self.last_event_type == eventType and label == self.last_label:
                                    limit_time = self.EVENT_TYPE_LIMITS.get(eventType, 10)
                                    if delta_time < limit_time:                                    
                                        accept_event = False

                                # Because there are 2 detector so a event can be detected by both detector.
                                # So if 2 detection is founded within a timning constraint a event is removed 
                                elif self.last_event_type != eventType and label == self.last_label:
                                    if eventType == 0:
                                        limit_time = self.EVENT_LOWDEC_2_WAMMA_LIMITS
                                    else:
                                        limit_time = self.EVENT_WAMMA_2_LOWDEC_LIMITS
                                    if delta_time < limit_time and abs(self.last_event_P_Mean - P_Mean_2) / P_Mean_2 < .2:                                    
                                        accept_event = False

                                # 3. Different label, but similar P_Mean
                                # Most of the time It is rarely seen that two event produce the same power
                                # So it is probally the transient state of the event
                                elif label != self.last_label and abs(self.last_event_P_Mean - P_Mean_2) / P_Mean_2 < .2:
                                    if eventType == self.last_event_type:
                                        limit_time = self.EVENT_TYPE_LIMITS.get(eventType, 10)
                                    else:
                                        if eventType == 0:
                                            limit_time = self.EVENT_LOWDEC_2_WAMMA_LIMITS
                                        else:
                                            limit_time = self.EVENT_WAMMA_2_LOWDEC_LIMITS
                                    #print(f"Limit time {limit_time}, delta time {delta_time}")
                                    if delta_time < limit_time:
                                        accept_event = False
                            # If it is a real event
                            if accept_event:
                                self.last_event_time = idx
                                self.last_event_type = eventType
                                self.last_label = label
                                self.last_event_P_Mean = P_Mean_2
                                if plot == 1:
                                    plt_event_window_1(self.Power,self.SAMPLING_RATE,start1,start2,base,bwd_sec)
                                    system.plot_IV(start1, start2, file=str(self.csv_path).split('/')[-1])
                                elif plot == 2:
                                    plt_event_window_2(self.Power,self.SAMPLING_RATE,start1,start2,base)
                                    system.plot_IV(start1, start2, file=str(self.csv_path).split('/')[-1])
                                if return_data:
                                    event_data.append({
                                        "file": os.path.basename(self.csv_path).split('.')[0],
                                        "label": label,
                                        "confidence": confidence,
                                        "start1": start1,
                                        "start2": start2
                                    })
        if return_data:
            return event_data, start2-start1
                                