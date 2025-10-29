# Script to load trained model and run a prediction on the last 30s of a CSV file

import os
import time
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import to_categorical

model = load_model('diver_forecast_danger_phase_model.h5')

input_folder = 'input'
output_folder = 'output'
os.makedirs(output_folder, exist_ok=True)
os.makedirs(input_folder, exist_ok=True)

# Clean and convert vital signs

def parse_val(s):
    return float(s.split(':')[1].split()[0])

def process_window(window):
    vitals = []
    for _, row in window.iterrows():
        hr = parse_val(row['vital_signs'].split(',')[0])
        spo2 = float(row['vital_signs'].split('SpO2: ')[1].split('%')[0])
        pressure = float(row['vital_signs'].split('Pressure: ')[1].split(' ')[0])
        temp = float(row['vital_signs'].split('Temp: ')[1].split(' ')[0])
        depth = float(row['vital_signs'].split('Depth: ')[1].split(' ')[0])
        bodytemp = float(row['vital_signs'].split('BodyTemp: ')[1].split(' ')[0])
        vitals.append([hr, spo2, pressure, temp, depth, bodytemp])
    return np.array(vitals)

# Poll for input CSVs
while True:
    files = [f for f in os.listdir(input_folder) if f.endswith('.csv')]
    for file in files:
        input_path = os.path.join(input_folder, file)
        output_path = os.path.join(output_folder, file)

        df = pd.read_csv(input_path)
        window = df.tail(6)
        X_input = process_window(window)
        X_input = np.expand_dims(X_input, axis=0)

        dummy_phase = np.zeros((1, 4))
        forecast, danger, phase = model.predict([X_input, dummy_phase], verbose=0)

        result = pd.DataFrame({
            'predicted_danger_class': [np.argmax(danger[0])],
            'predicted_phase_class': [np.argmax(phase[0])]
        })
        result.to_csv(output_path, index=False)
        os.remove(input_path)

    time.sleep(5)