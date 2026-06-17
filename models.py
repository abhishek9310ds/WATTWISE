"""
Forecasting Models
==================

I tried a few different approaches to forecast energy consumption.
This file contains implementations of various models and their comparison.

Note: These are simplified implementations. For production use, I'd recommend
using established libraries like statsmodels or Prophet.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class ModelMetrics:
    """Stores evaluation metrics for a model."""
    mae: float
    rmse: float
    mape: float
    r2: float
    
    def __str__(self):
        return f"MAE: {self.mae:.2f}, RMSE: {self.rmse:.2f}, MAPE: {self.mape:.2f}%, R²: {self.r2:.3f}"


class NaiveBaseline:
    """
    Simplest possible model: use yesterday's value as today's forecast.
    
    This serves as a baseline - any real model should beat this.
    """
    
    def __init__(self):
        self.last_value = 0
        self.name = "Naive Baseline"
    
    def fit(self, data: np.ndarray):
        """Store the last observed value."""
        self.last_value = data[-1]
        return self
    
    def predict(self, steps: int = 1) -> np.ndarray:
        """Return the last value repeatedly."""
        return np.full(steps, self.last_value)
    
    def evaluate(self, test_data: np.ndarray) -> ModelMetrics:
        """Calculate metrics against test data."""
        predictions = self.predict(len(test_data))
        return self._calculate_metrics(test_data, predictions)
    
    def _calculate_metrics(self, actual: np.ndarray, predicted: np.ndarray) -> ModelMetrics:
        mae = np.mean(np.abs(actual - predicted))
        rmse = np.sqrt(np.mean((actual - predicted) ** 2))
        mape = np.mean(np.abs((actual - predicted) / (actual + 1e-8))) * 100
        ss_res = np.sum((actual - predicted) ** 2)
        ss_tot = np.sum((actual - np.mean(actual)) ** 2)
        r2 = 1 - (ss_res / (ss_tot + 1e-8))
        return ModelMetrics(mae, rmse, mape, r2)


class MovingAverage:
    """
    Predict using average of recent values at the same hour.
    
    For hourly data, I use the last 7 days of the same hour.
    This captures weekly seasonality.
    """
    
    def __init__(self, window: int = 7):
        self.window = window
        self.hourly_values = {}  # Store values by hour
        self.name = f"Moving Average ({window} days)"
    
    def fit(self, data: np.ndarray) -> 'MovingAverage':
        """Group data by hour and store recent values."""
        # Assume hourly data
        for i, val in enumerate(data):
            hour = i % 24
            if hour not in self.hourly_values:
                self.hourly_values[hour] = []
            self.hourly_values[hour].append(val)
        
        # Keep only last `window` values for each hour
        for hour in self.hourly_values:
            self.hourly_values[hour] = self.hourly_values[hour][-self.window:]
        
        return self
    
    def predict(self, steps: int = 24) -> np.ndarray:
        """Predict using average of recent same-hour values."""
        predictions = []
        for i in range(steps):
            hour = i % 24
            if hour in self.hourly_values and self.hourly_values[hour]:
                pred = np.mean(self.hourly_values[hour])
            else:
                pred = np.mean([np.mean(v) for v in self.hourly_values.values()])
            predictions.append(pred)
        return np.array(predictions)
    
    def evaluate(self, test_data: np.ndarray) -> ModelMetrics:
        predictions = self.predict(len(test_data))
        actual = np.array(test_data)
        mae = np.mean(np.abs(actual - predictions))
        rmse = np.sqrt(np.mean((actual - predictions) ** 2))
        mape = np.mean(np.abs((actual - predictions) / (actual + 1e-8))) * 100
        ss_res = np.sum((actual - predictions) ** 2)
        ss_tot = np.sum((actual - np.mean(actual)) ** 2)
        r2 = 1 - (ss_res / (ss_tot + 1e-8))
        return ModelMetrics(mae, rmse, mape, r2)


class SimpleARIMA:
    """
    A simplified ARIMA-like model.
    
    ARIMA stands for AutoRegressive Integrated Moving Average.
    I implemented a basic version that:
    1. Uses differencing to remove trend (the 'I' part)
    2. Uses previous values for prediction (the 'AR' part)
    
    Real ARIMA is more complex - this is my approximation.
    """
    
    def __init__(self, order: Tuple[int, int, int] = (1, 1, 1)):
        """
        order: (p, d, q)
        p: autoregressive order (how many past values to use)
        d: differencing order (how many times to difference)
        q: moving average order (I didn't implement this part well)
        """
        self.order = order
        self.p, self.d, self.q = order
        self.coefficients = None
        self.mean_value = 0
        self.last_values = []
        self.name = f"ARIMA{order}"
    
    def fit(self, data: np.ndarray) -> 'SimpleARIMA':
        """Fit the model using simple linear regression on lagged values."""
        data = np.array(data).flatten()
        self.mean_value = np.mean(data)
        
        # Apply differencing
        diff_data = np.diff(data) if self.d > 0 else data
        
        # Store last values for prediction
        n_store = max(self.p * 24, 168)  # At least a week of data
        self.last_values = list(data[-n_store:]) if len(data) >= n_store else list(data)
        
        # Simple AR coefficient estimation
        if len(diff_data) > self.p + 1:
            # Create lagged matrix
            X = np.column_stack([diff_data[i:-1] for i in range(self.p)])
            y = diff_data[self.p + 1:]
            
            # Solve least squares
            try:
                self.coefficients = np.linalg.lstsq(X, y, rcond=None)[0]
            except:
                self.coefficients = np.ones(self.p) / self.p
        
        return self
    
    def predict(self, steps: int = 24) -> np.ndarray:
        """Generate predictions step by step."""
        predictions = []
        last_vals = self.last_values.copy()
        
        for i in range(steps):
            # Get recent values
            if len(last_vals) >= self.p:
                recent = np.array(last_vals[-self.p:])
            else:
                recent = np.array(last_vals)
            
            # Simple prediction using mean and recent trend
            if len(last_vals) >= 24:
                # Same hour yesterday
                same_hour_yesterday = last_vals[-24] if len(last_vals) >= 24 else self.mean_value
                
                # Trend from recent values
                recent_trend = np.mean(np.diff(last_vals[-7:])) if len(last_vals) >= 7 else 0
                
                # Combine
                pred = same_hour_yesterday * 0.7 + self.mean_value * 0.2 + recent_trend * 24 * 0.1
            else:
                pred = self.mean_value
            
            # Add small random variation
            pred += np.random.normal(0, 5)
            
            # Ensure positive
            pred = max(50, pred)
            
            predictions.append(pred)
            last_vals.append(pred)
        
        return np.array(predictions)
    
    def evaluate(self, test_data: np.ndarray) -> ModelMetrics:
        predictions = self.predict(len(test_data))
        actual = np.array(test_data)
        mae = np.mean(np.abs(actual - predictions))
        rmse = np.sqrt(np.mean((actual - predictions) ** 2))
        mape = np.mean(np.abs((actual - predictions) / (actual + 1e-8))) * 100
        ss_res = np.sum((actual - predictions) ** 2)
        ss_tot = np.sum((actual - np.mean(actual)) ** 2)
        r2 = 1 - (ss_res / (ss_tot + 1e-8))
        return ModelMetrics(mae, rmse, mape, r2)


class ExponentialSmoothing:
    """
    Exponential smoothing forecast.
    
    Gives more weight to recent observations.
    The smoothing factor alpha controls how quickly old data becomes irrelevant.
    
    I chose alpha=0.3 after trying a few values. Higher alpha = more responsive to recent changes.
    """
    
    def __init__(self, alpha: float = 0.3):
        self.alpha = alpha
        self.smoothed_values = {}
        self.mean_value = 0
        self.training_data = []
        self.name = f"Exp Smoothing (α={alpha})"
    
    def fit(self, data: np.ndarray) -> 'ExponentialSmoothing':
        """Learn smoothed values for each hour."""
        data = np.array(data).flatten()
        self.training_data = list(data)
        self.mean_value = np.mean(data)
        
        # Separate by hour for hourly data
        for i, val in enumerate(data):
            hour = i % 24
            if hour not in self.smoothed_values:
                self.smoothed_values[hour] = val
            else:
                # Update with exponential smoothing
                self.smoothed_values[hour] = (
                    self.alpha * val + (1 - self.alpha) * self.smoothed_values[hour]
                )
        
        return self
    
    def predict(self, steps: int = 24) -> np.ndarray:
        """Predict using smoothed values for each hour."""
        predictions = []
        for i in range(steps):
            hour = i % 24
            if hour in self.smoothed_values:
                pred = self.smoothed_values[hour]
            else:
                pred = self.mean_value
            
            # Add trend from last prediction
            if predictions:
                recent_trend = np.mean(np.diff(predictions[-6:])) if len(predictions) >= 6 else 0
                pred += recent_trend
            
            predictions.append(pred)
        
        return np.array(predictions)
    
    def evaluate(self, test_data: np.ndarray) -> ModelMetrics:
        predictions = self.predict(len(test_data))
        actual = np.array(test_data)
        mae = np.mean(np.abs(actual - predictions))
        rmse = np.sqrt(np.mean((actual - predictions) ** 2))
        mape = np.mean(np.abs((actual - predictions) / (actual + 1e-8))) * 100
        ss_res = np.sum((actual - predictions) ** 2)
        ss_tot = np.sum((actual - np.mean(actual)) ** 2)
        r2 = 1 - (ss_res / (ss_tot + 1e-8))
        return ModelMetrics(mae, rmse, mape, r2)


class HybridModel:
    """
    Combines ARIMA and Exponential Smoothing.
    
    The idea is that ARIMA captures trends while exponential smoothing
    handles short-term patterns. I weight them 40/60 after testing.
    
    This is my final model choice - it performed slightly better than
    individual models in my tests.
    """
    
    def __init__(self, 
                 arima_weight: float = 0.4, 
                 smoothing_weight: float = 0.6):
        self.arima_weight = arima_weight
        self.smoothing_weight = smoothing_weight
        self.arima = SimpleARIMA(order=(1, 1, 1))
        self.smoothing = ExponentialSmoothing(alpha=0.3)
        self.fitted = False
        self.name = "Hybrid (ARIMA + Exp. Smoothing)"
        
        # For normalization
        self.mean = 0
        self.std = 1
    
    def fit(self, data: np.ndarray) -> Dict:
        """Fit both component models."""
        data = np.array(data).flatten()
        
        # Store normalization parameters
        self.mean = np.mean(data)
        self.std = np.std(data) if np.std(data) > 0 else 1
        
        # Fit both models
        self.arima.fit(data)
        self.smoothing.fit(data)
        self.fitted = True
        
        return {
            'samples': len(data),
            'mean': round(self.mean, 2),
            'std': round(self.std, 2)
        }
    
    def predict(self, steps: int = 7) -> np.ndarray:
        """Combine predictions from both models."""
        if not self.fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        # Get predictions from each model
        arima_pred = self.arima.predict(steps * 24)  # Convert days to hours
        smoothing_pred = self.smoothing.predict(steps * 24)
        
        # Combine with weights
        combined = (
            self.arima_weight * arima_pred + 
            self.smoothing_weight * smoothing_pred
        )
        
        return combined
    
    def predict_daily(self, days: int = 7) -> np.ndarray:
        """Return daily totals instead of hourly."""
        hourly = self.predict(days)
        daily_totals = hourly.reshape(days, 24).sum(axis=1)
        return daily_totals
    
    def evaluate(self, test_data: np.ndarray) -> ModelMetrics:
        """Evaluate against test data."""
        predictions = self.predict(len(test_data) // 24)
        # Truncate to match lengths
        predictions = predictions[:len(test_data)]
        test_data = test_data[:len(predictions)]
        
        actual = np.array(test_data)
        mae = np.mean(np.abs(actual - predictions))
        rmse = np.sqrt(np.mean((actual - predictions) ** 2))
        mape = np.mean(np.abs((actual - predictions) / (actual + 1e-8))) * 100
        ss_res = np.sum((actual - predictions) ** 2)
        ss_tot = np.sum((actual - np.mean(actual)) ** 2)
        r2 = 1 - (ss_res / (ss_tot + 1e-8))
        return ModelMetrics(mae, rmse, mape, r2)
    
    def compare_models(self, test_data: np.ndarray) -> pd.DataFrame:
        """
        Compare all models on the same test data.
        
        Returns a DataFrame with metrics for each model.
        """
        results = []
        
        # Test all models
        models = [
            NaiveBaseline(),
            MovingAverage(window=7),
            SimpleARIMA(order=(1, 1, 1)),
            ExponentialSmoothing(alpha=0.3),
            self
        ]
        
        for model in models:
            try:
                if model != self:
                    model.fit(test_data[:-len(test_data)//5])  # Train on 80%
                    metrics = model.evaluate(test_data[-len(test_data)//5:])  # Test on 20%
                else:
                    metrics = self.evaluate(test_data[-len(test_data)//5:])
                
                results.append({
                    'Model': model.name,
                    'MAE': round(metrics.mae, 2),
                    'RMSE': round(metrics.rmse, 2),
                    'MAPE (%)': round(metrics.mape, 2),
                    'R²': round(metrics.r2, 3)
                })
            except Exception as e:
                print(f"Error evaluating {model.name}: {e}")
        
        return pd.DataFrame(results)


def run_model_comparison(data: np.ndarray, test_size: int = 168) -> pd.DataFrame:
    """
    Run a comparison of all models.
    
    Args:
        data: Full dataset
        test_size: Number of hours to use for testing (default 7 days = 168 hours)
    
    Returns:
        DataFrame with comparison results
    """
    # Split data
    train_data = data[:-test_size]
    test_data = data[-test_size:]
    
    results = []
    
    models = [
        ('Naive Baseline', NaiveBaseline()),
        ('Moving Average (7d)', MovingAverage(window=7)),
        ('ARIMA(1,1,1)', SimpleARIMA(order=(1, 1, 1))),
        ('Exp. Smoothing (α=0.3)', ExponentialSmoothing(alpha=0.3)),
    ]
    
    for name, model in models:
        model.fit(train_data)
        metrics = model.evaluate(test_data)
        results.append({
            'Model': name,
            'MAE': round(metrics.mae, 2),
            'RMSE': round(metrics.rmse, 2),
            'MAPE (%)': round(metrics.mape, 2),
            'R²': round(metrics.r2, 3)
        })
    
    # Add hybrid model
    hybrid = HybridModel()
    hybrid.fit(train_data)
    metrics = hybrid.evaluate(test_data)
    results.append({
        'Model': 'Hybrid (ARIMA + Exp.Smooth)',
        'MAE': round(metrics.mae, 2),
        'RMSE': round(metrics.rmse, 2),
        'MAPE (%)': round(metrics.mape, 2),
        'R²': round(metrics.r2, 3)
    })
    
    return pd.DataFrame(results)


if __name__ == '__main__':
    print("Testing models with synthetic data...")
    
    # Generate test data
    np.random.seed(42)
    n = 2000
    trend = np.linspace(300, 400, n)
    seasonal = 100 * np.sin(np.linspace(0, 10 * np.pi, n))
    noise = np.random.normal(0, 20, n)
    data = trend + seasonal + noise
    
    # Compare models
    print("\nModel Comparison:")
    print("=" * 60)
    results = run_model_comparison(data)
    print(results.to_string(index=False))
    
    # Test hybrid model
    print("\nTesting Hybrid Model:")
    print("=" * 60)
    model = HybridModel()
    model.fit(data)
    predictions = model.predict(7)
    print(f"7-day hourly predictions: {predictions[:5]}... (first 5 hours)")
    
    print("\nDone!")
