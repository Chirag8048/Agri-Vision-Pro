# database/database.py
import sqlite3
import datetime

class DiagnosticDB:
    def __init__(self, db_path="database/history.db"):
        self.db_path = db_path
        self.init_db()

    def init_db(self):
        """Initializes the thread-safe historical schema if it does not exist."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT,
                    crop_type TEXT,
                    diagnosis TEXT,
                    confidence REAL,
                    severity TEXT
                )
            """)
            conn.commit()

    def log_prediction(self, crop_type, diagnosis, confidence, severity):
        """Logs an active inference diagnostic session directly to disk."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            cursor.execute("""
                INSERT INTO history (timestamp, crop_type, diagnosis, confidence, severity)
                VALUES (?, ?, ?, ?, ?)
            """, (timestamp, crop_type, diagnosis, float(confidence), severity))
            conn.commit()

    def fetch_all_records(self):
        """Retrieves history sorted by the most recent transaction."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT timestamp, crop_type, diagnosis, confidence, severity FROM history ORDER BY id DESC")
            return cursor.fetchall()