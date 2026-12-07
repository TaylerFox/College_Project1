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
def save_experiment(model_name, metrics):
    if not isinstance(metrics, dict):
            raise TypeError("Вы должны вставить словарь вторым аргументом")
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO experiments (model_name) VALUES (%s) RETURNING id",
        (model_name,)
    )
    exp_id = cur.fetchone()[0]

    for name, value in metrics.items():
        cur.execute(
            "INSERT INTO metrics (experiment_id, metric_name, value) VALUES (%s, %s, %s)",
            (exp_id, name, float(value))
        )
    conn.commit()
    cur.close()
    conn.close()


if __name__ == "__main__":
    create_tables()
    save_experiment("logreg", 123)