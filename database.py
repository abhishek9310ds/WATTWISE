"""
Database Module
===============

Simple SQLite database for storing results.

I used SQLite because:
- It's built into Python (no installation needed)
- It works fine for small projects
- It saves data to a file, so it persists between runs

Tables:
- forecasts: Stores prediction history
- model_states: Stores trained models
- anomalies: Stores detected anomalies
"""

import sqlite3
import os
import pickle
import json
from datetime import datetime
from typing import List, Dict, Optional, Any
import numpy as np

# Database path
DB_PATH = 'wattwise.db'
MODELS_DIR = 'models'

# Ensure models directory exists
os.makedirs(MODELS_DIR, exist_ok=True)


def get_connection() -> sqlite3.Connection:
    """Get database connection."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Initialize database tables."""
    conn = get_connection()
    cursor = conn.cursor()
    
    # Forecasts table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS forecasts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            predictions TEXT NOT NULL,
            days INTEGER DEFAULT 7,
            model_type TEXT DEFAULT 'HybridModel'
        )
    ''')
    
    # Model states table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS model_states (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            model_name TEXT NOT NULL,
            model_path TEXT NOT NULL,
            metrics TEXT
        )
    ''')
    
    # Anomalies table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS anomalies (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            detected_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            timestamp TEXT NOT NULL,
            energy_kwh REAL NOT NULL,
            expected_kwh REAL,
            anomaly_type TEXT,
            severity TEXT
        )
    ''')
    
    conn.commit()
    conn.close()
    print("✅ Database initialized successfully")


def save_forecast(predictions: np.ndarray, days: int = 7) -> int:
    """
    Save forecast predictions to database.
    
    Args:
        predictions: Numpy array of predictions
        days: Number of forecast days
        
    Returns:
        Forecast ID
    """
    conn = get_connection()
    cursor = conn.cursor()
    
    predictions_json = json.dumps(predictions.tolist() if hasattr(predictions, 'tolist') else list(predictions))
    
    cursor.execute('''
        INSERT INTO forecasts (predictions, days, model_type)
        VALUES (?, ?, ?)
    ''', (predictions_json, days, 'HybridModel'))
    
    forecast_id = cursor.lastrowid
    conn.commit()
    conn.close()
    
    return forecast_id


def get_latest_forecast() -> Optional[Dict]:
    """Get the most recent forecast."""
    conn = get_connection()
    cursor = conn.cursor()
    
    cursor.execute('''
        SELECT * FROM forecasts 
        ORDER BY created_at DESC 
        LIMIT 1
    ''')
    
    row = cursor.fetchone()
    conn.close()
    
    if row:
        return {
            'id': row['id'],
            'created_at': row['created_at'],
            'predictions': json.loads(row['predictions']),
            'days': row['days'],
            'model_type': row['model_type']
        }
    return None


def get_forecast_history(limit: int = 10) -> List[Dict]:
    """Get forecast history."""
    conn = get_connection()
    cursor = conn.cursor()
    
    cursor.execute('''
        SELECT * FROM forecasts 
        ORDER BY created_at DESC 
        LIMIT ?
    ''', (limit,))
    
    rows = cursor.fetchall()
    conn.close()
    
    return [{
        'id': row['id'],
        'created_at': row['created_at'],
        'predictions': json.loads(row['predictions']),
        'days': row['days'],
        'model_type': row['model_type']
    } for row in rows]


def save_model_state(model: Any, filepath: str) -> bool:
    """
    Save model state to file.
    
    Args:
        model: Model object to save
        filepath: Path to save model
        
    Returns:
        True if successful
    """
    try:
        full_path = os.path.join(MODELS_DIR, os.path.basename(filepath))
        with open(full_path, 'wb') as f:
            pickle.dump(model, f)
        
        # Record in database
        conn = get_connection()
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO model_states (model_name, model_path)
            VALUES (?, ?)
        ''', ('HybridModel', full_path))
        conn.commit()
        conn.close()
        
        return True
    except Exception as e:
        print(f"Error saving model: {e}")
        return False


def load_model_state(filepath: str) -> Optional[Any]:
    """
    Load model state from file.
    
    Args:
        filepath: Path to model file
        
    Returns:
        Model object or None
    """
    try:
        full_path = os.path.join(MODELS_DIR, os.path.basename(filepath))
        if os.path.exists(full_path):
            with open(full_path, 'rb') as f:
                return pickle.load(f)
    except Exception as e:
        print(f"Error loading model: {e}")
    return None


def save_anomaly(timestamp: str, energy_kwh: float, expected_kwh: float = None,
                 anomaly_type: str = 'statistical', severity: str = 'medium') -> int:
    """
    Save detected anomaly to database.
    
    Args:
        timestamp: Timestamp of anomaly
        energy_kwh: Actual energy value
        expected_kwh: Expected energy value
        anomaly_type: Type of anomaly
        severity: Severity level
        
    Returns:
        Anomaly ID
    """
    conn = get_connection()
    cursor = conn.cursor()
    
    cursor.execute('''
        INSERT INTO anomalies (timestamp, energy_kwh, expected_kwh, anomaly_type, severity)
        VALUES (?, ?, ?, ?, ?)
    ''', (timestamp, energy_kwh, expected_kwh, anomaly_type, severity))
    
    anomaly_id = cursor.lastrowid
    conn.commit()
    conn.close()
    
    return anomaly_id


def get_anomalies(limit: int = 100) -> List[Dict]:
    """Get recent anomalies."""
    conn = get_connection()
    cursor = conn.cursor()
    
    cursor.execute('''
        SELECT * FROM anomalies 
        ORDER BY detected_at DESC 
        LIMIT ?
    ''', (limit,))
    
    rows = cursor.fetchall()
    conn.close()
    
    return [dict(row) for row in rows]


if __name__ == '__main__':
    # Test database
    init_db()
    print("Database test complete!")
