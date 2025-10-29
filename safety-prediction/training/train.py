# CNN+LSTM model with forecast-based danger prediction, physiology-aware attention, and dive phase classifier

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, LSTM, Conv1D, Dropout, Softmax, Concatenate, Multiply
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical

# Example data format
# X: shape (samples, time_steps, features)
# Y_forecast: shape (samples, forecast_steps, features) → vitals to forecast
# Y_danger: shape (samples,) as class labels (e.g. 0 = normal, 1 = DCS, etc.)
# Y_phase: shape (samples,) as class labels (e.g. 0 = pre-dive, 1 = descent, 2 = bottom, 3 = ascent)

X = np.load('X_sequences.npy')
Y_forecast = np.load('Y_forecast.npy')
Y_danger = np.load('Y_danger.npy')
Y_phase = np.load('Y_phase.npy')

Y_danger_cat = to_categorical(Y_danger)
Y_phase_cat = to_categorical(Y_phase)

# Physiology-aware attention layer
def attention_with_phase(inputs, phase_input):
    phase_expanded = tf.keras.layers.RepeatVector(inputs.shape[1])(phase_input)
    context = Concatenate()([inputs, phase_expanded])
    score = Dense(inputs.shape[-1], activation='tanh')(context)
    score = Dense(1)(score)
    attention_weights = tf.nn.softmax(score, axis=1)
    context_vector = tf.reduce_sum(inputs * attention_weights, axis=1)
    return context_vector

# Model definition
def build_model(input_shape, forecast_steps, num_vital_features, num_danger_classes, num_phase_classes):
    x_in = Input(shape=input_shape)
    phase_in = Input(shape=(num_phase_classes,))

    x = Conv1D(32, kernel_size=3, activation='relu', padding='same')(x_in)
    x = LSTM(64, return_sequences=True)(x)

    context_vector = attention_with_phase(x, phase_in)

    x_forecast = Dense(forecast_steps * num_vital_features)(context_vector)
    x_forecast = tf.reshape(x_forecast, (-1, forecast_steps, num_vital_features))

    x_danger = Dense(64, activation='relu')(context_vector)
    x_danger = Dropout(0.3)(x_danger)
    out_danger = Dense(num_danger_classes, activation='softmax')(x_danger)

    x_phase = Dense(32, activation='relu')(context_vector)
    out_phase = Dense(num_phase_classes, activation='softmax')(x_phase)

    model = Model(inputs=[x_in, phase_in], outputs=[x_forecast, out_danger, out_phase])
    return model

# Hyperparameters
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
