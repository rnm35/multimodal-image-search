import sqlite3
import os

#database setup
def init_db():
    #relative path - can change to absolute path
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

    data_dir = os.path.join(base_dir, "data")
    os.makedirs(data_dir, exist_ok=True)

    db_path = os.path.join(data_dir, "image_metadata.db")
    
    conn = sqlite3.connect(db_path)
    c = conn.cursor()

    #expand with additional metadata later
    c.execute('''
        CREATE TABLE IF NOT EXISTS images (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT,
            filepath TEXT,
            embedding_path TEXT,
            caption TEXT
        )
    ''')

    conn.commit()
    conn.close()
    print("Database initialized at", db_path)


if __name__ == "__main__":
    init_db()
