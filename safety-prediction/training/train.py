# CNN+LSTM model with forecast-based danger prediction, physiology-aware multi-head attention, and dive phase classifier (enhanced)

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, LSTM, Conv1D, Dropout, LayerNormalization, MultiHeadAttention, GlobalAveragePooling1D
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical

X = np.load('training_data/X_sequences.npy')
Y_forecast = np.load('training_data/Y_forecast.npy')
Y_danger = np.load('training_data/Y_danger.npy')
Y_phase = np.load('training_data/Y_phase.npy')

Y_danger_cat = to_categorical(Y_danger)
Y_phase_cat = to_categorical(Y_phase)

def build_model(input_shape, forecast_steps, num_vital_features, num_danger_classes, num_phase_classes):
    x_in = Input(shape=input_shape)
    phase_in = Input(shape=(num_phase_classes,))

    x = Conv1D(32, kernel_size=3, activation='relu', padding='same')(x_in)
    x = LSTM(64, return_sequences=True)(x)
    x = LayerNormalization()(x)

    attention = MultiHeadAttention(num_heads=2, key_dim=32)(x, x)
    context_vector = GlobalAveragePooling1D()(attention)

    x_forecast = Dense(128, activation='relu')(context_vector)
    x_forecast = Dense(forecast_steps * num_vital_features)(x_forecast)
    x_forecast = tf.reshape(x_forecast, (-1, forecast_steps, num_vital_features))

    x_danger = Dense(64, activation='relu')(context_vector)
    x_danger = Dropout(0.3)(x_danger)
    x_danger = Dense(32, activation='relu')(x_danger)
    out_danger = Dense(num_danger_classes, activation='softmax')(x_danger)

    x_phase = Dense(32, activation='relu')(context_vector)
    x_phase = Dropout(0.2)(x_phase)
    out_phase = Dense(num_phase_classes, activation='softmax')(x_phase)

    model = Model(inputs=[x_in, phase_in], outputs=[x_forecast, out_danger, out_phase])
    return model

forecast_steps = Y_forecast.shape[1]
num_vital_features = Y_forecast.shape[2]
num_danger_classes = Y_danger_cat.shape[1]
num_phase_classes = Y_phase_cat.shape[1]

model = build_model(X.shape[1:], forecast_steps, num_vital_features, num_danger_classes, num_phase_classes)
model.compile(optimizer=Adam(0.001),
              loss=['mse', 'categorical_crossentropy', 'categorical_crossentropy'],
              loss_weights=[0.5, 1.0, 0.5],
              metrics=['accuracy'])

model.fit([X, Y_phase_cat], [Y_forecast, Y_danger_cat, Y_phase_cat],
          epochs=20, batch_size=32, validation_split=0.2, shuffle=True)

model.save('diver_forecast_danger_phase_model.h5')
