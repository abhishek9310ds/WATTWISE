import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from statsmodels.tsa.arima.model import ARIMA
import warnings
warnings.filterwarnings('ignore')

class HybridModel:
    def __init__(self, lstm_epochs=20, arima_order=(5, 1, 2)):
        self.lstm_epochs, self.arima_order = lstm_epochs, arima_order
        self.lstm_model, self.arima_model = None, None
        self.scaler, self.sequence_length = MinMaxScaler(), 24
        self.data_mean, self.last_sequence = None, None

    def create_sequences(self, data, seq_len):
        X = [data[i:i+seq_len] for i in range(len(data)-seq_len)]
        y = [data[i+seq_len] for i in range(len(data)-seq_len)]
        return np.array(X), np.array(y)

    def fit(self, data):
        data = np.array(data).reshape(-1, 1)
        self.data_mean = np.mean(data)
        scaled = self.scaler.fit_transform(data)
        self.last_sequence = scaled[-self.sequence_length:].copy()
        if len(data) > self.sequence_length:
            X, y = self.create_sequences(scaled, self.sequence_length)
            if len(X) > 0:
                m = Sequential([
                    LSTM(32, activation='relu', input_shape=(self.sequence_length, 1)), Dropout(0.2),
                    Dense(16, activation='relu'), Dense(1)
                ])
                m.compile(optimizer='adam', loss='mse')
                m.fit(X, y, epochs=self.lstm_epochs, batch_size=16, verbose=0)
                self.lstm_model = m
        try:
            self.arima_model = ARIMA(data.flatten(), order=self.arima_order).fit()
        except: self.arima_model = None
        return self.scaler

    def predict(self, steps=7):
        if self.lstm_model is None:
            return np.array([self.data_mean]*steps)
        seq = self.last_sequence.reshape(1, self.sequence_length, 1).copy()
        lstm_preds = []
        for _ in range(steps):
            lstm_pred = self.lstm_model.predict(seq, verbose=0)
            lstm_preds.append(lstm_pred[0, 0])
            seq = np.vstack([seq[0, 1:, :], lstm_pred.reshape(1, 1)]).reshape(1, self.sequence_length, 1)
        lstm_preds = self.scaler.inverse_transform(np.array(lstm_preds).reshape(-1, 1)).flatten()
        if self.arima_model:
            try: 
                arima_preds = self.arima_model.get_forecast(steps=steps).predicted_mean
                hybrid_preds = (lstm_preds*0.6 + arima_preds*0.4)
            except: hybrid_preds = lstm_preds
        else: hybrid_preds = lstm_preds
        return np.maximum(hybrid_preds, 0)
