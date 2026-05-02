import sqlite3
import joblib
import logging
import numpy as np
from datetime import datetime
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.interval import IntervalTrigger

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.FileHandler('batch.log'), logging.StreamHandler()]
)
logger = logging.getLogger(__name__)


class BatchPredictor:
    
    def __init__(self, db='ml_data.db', model='model.joblib'):
        self.db = db
        self.model = joblib.load(model)
        self._init_db()
    
    def _init_db(self):
        conn = sqlite3.connect(self.db)
        cursor = conn.cursor()
        
        cursor.execute('''CREATE TABLE IF NOT EXISTS input_data (
            id INTEGER PRIMARY KEY, feature_1 REAL, feature_2 REAL, 
            feature_3 REAL, feature_4 REAL, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)''')
        
        cursor.execute('''CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY, input_data_id INTEGER, prediction REAL, 
            prediction_timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP)''')
        
        conn.commit()
        conn.close()
        logger.info("DB initialized")
    
    def run(self):
        conn = sqlite3.connect(self.db)
        cursor = conn.cursor()
        
        cursor.execute('''SELECT id, feature_1, feature_2, feature_3, feature_4 
                         FROM input_data WHERE id NOT IN (SELECT input_data_id FROM predictions)''')
        rows = cursor.fetchall()
        
        if not rows:
            logger.info("No new data")
            conn.close()
            return
        
        logger.info(f"Processing {len(rows)} rows")
        
        for input_id, *features in rows:
            X = np.array([features]).reshape(1, -1)
            pred = self.model.predict(X)[0]
            
            cursor.execute('''INSERT INTO predictions (input_data_id, prediction) 
                            VALUES (?, ?)''', (input_id, pred))
        
        conn.commit()
        conn.close()
        logger.info(f"Saved {len(rows)} predictions")
    
    def start(self, interval_minutes=5):
        scheduler = BackgroundScheduler()
        scheduler.add_job(self.run, trigger=IntervalTrigger(minutes=interval_minutes))
        scheduler.start()
        logger.info(f"Started. Running every {interval_minutes} min")
        
        try:
            while True:
                import time
                time.sleep(1)
        except KeyboardInterrupt:
            scheduler.shutdown()
            logger.info("Stopped")


if __name__ == "__main__":
    predictor = BatchPredictor()
    predictor.start()