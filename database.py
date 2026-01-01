import sqlite3, json, os
DB_PATH = 'wattwise.db'

def init_db():
    with sqlite3.connect(DB_PATH) as c:
        c.execute('CREATE TABLE IF NOT EXISTS forecasts (id INTEGER PRIMARY KEY, predictions TEXT, days INT, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)')
        c.execute('CREATE TABLE IF NOT EXISTS model_state (id INTEGER PRIMARY KEY, model_path TEXT, updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)')

def save_forecast(predictions, days):
    with sqlite3.connect(DB_PATH) as c:
        c.execute('INSERT INTO forecasts (predictions, days) VALUES (?, ?)', (json.dumps(list(predictions)), days))
        c.commit()

def get_latest_forecast():
    with sqlite3.connect(DB_PATH) as c:
        r = c.execute('SELECT predictions, days FROM forecasts ORDER BY created_at DESC LIMIT 1').fetchone()
        if r: return {'predictions': json.loads(r[0]), 'days': r[1]}
        return None

def save_model_state(model, path):
    import pickle
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f: pickle.dump(model, f)
