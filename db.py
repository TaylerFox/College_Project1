import psycopg2
from config import DB_PARAMS
def get_connection():
    return psycopg2.connect(**DB_PARAMS)
def create_tables():
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""CREATE TABLE IF NOT EXISTS experiments (
            id SERIAL PRIMARY KEY,
            model_name TEXT,
            created_at TIMESTAMP DEFAULT NOW()
        )""")
    cur.execute("""CREATE TABLE IF NOT EXISTS metrics (
            id SERIAL PRIMARY KEY,
            experiment_id INTEGER REFERENCES experiments(id),
            metric_name TEXT,
            value REAL
        )""")

    conn.commit()
    cur.close()
    conn.close()
if __name__ == "__main__":
    create_tables()