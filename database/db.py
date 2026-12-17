import logging

import psycopg2

from config import DB_PARAMS

logger = logging.getLogger(__name__)

def get_connection():
    try:
        return psycopg2.connect(**DB_PARAMS)

    except psycopg2.OperationalError as err:
        logger.error("возникла проблема с подключением к базе данных: %s", err)
        raise psycopg2.OperationalError(f"возникла проблема с подключением к базе данных: {err}")

    except psycopg2.Error as err:
        logger.error("возникла проблема с базой данных: %s", err)
        raise psycopg2.Error(f"возникла проблема с базой данных: {err}")


def create_tables():
    conn = get_connection()
    cur = conn.cursor()
    try:
        cur.execute("""CREATE TABLE IF NOT EXISTS users (
                    id SERIAL PRIMARY KEY,
                    username TEXT UNIQUE NOT NULL,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL CHECK (role IN ('user', 'admin')),
                    can_run_code BOOLEAN DEFAULT FALSE
                )""")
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
        cur.execute("ALTER TABLE experiments ADD COLUMN IF NOT EXISTS user_id "
                    "INTEGER REFERENCES users(id) ON DELETE SET NULL")
        conn.commit()
    except psycopg2.Error as err:
        conn.rollback()
        logger.error("Не удалось создать таблицы: %s", err)
        raise
    finally:
        cur.close()
        conn.close()


def save_experiment(model_name, metrics):
    conn = get_connection()
    cur = conn.cursor()
    try:
        if not isinstance(metrics, dict):
            raise TypeError("Вы должны вставить словарь вторым аргументом")
        cur.execute(
            "INSERT INTO experiments (model_name) VALUES (%s) RETURNING id", (model_name,)
        )
        exp_id = cur.fetchone()[0]

        for name, value in metrics.items():
            cur.execute(
                "INSERT INTO metrics (experiment_id, metric_name, value) VALUES (%s, %s, %s)",
                (exp_id, name, float(value)),
            )
        conn.commit()
        return exp_id

    except psycopg2.IntegrityError as err:
        logger.error("нарушена связь между таблицами: %s", err)
        raise psycopg2.IntegrityError(f"нарушена связь между таблицами: {err}")

    except psycopg2.ProgrammingError as err:
        logger.error("Произошла ошибка в SQL: %s", err)
        raise psycopg2.ProgrammingError(f"Произошла ошибка в SQL: {err}")

    except psycopg2.Error as err:
        conn.rollback()
        logger.error("Произошла ошибка Базы Данных: %s", err)
        raise psycopg2.Error(f"Произошла ошибка Базы Данных: {err}")

    finally:
        cur.close()
        conn.close()


def load_experiments():
    conn = get_connection()
    cur = conn.cursor()
    try:
        cur.execute(
            """SELECT e.id, e.model_name, e.created_at, m.metric_name, m.value
               FROM experiments e
               LEFT JOIN metrics m ON m.experiment_id = e.id
               ORDER BY e.id DESC"""
        )
        rows = cur.fetchall()
    finally:
        cur.close()
        conn.close()

    experiments = {}
    for exp_id, model_name, created_at, metric_name, value in rows:
        if exp_id not in experiments:
            experiments[exp_id] = {
                "id": exp_id,
                "model_name": model_name,
                "created_at": created_at,
                "metrics": {},
            }
        if metric_name is not None:
            experiments[exp_id]["metrics"][metric_name] = value
    return list(experiments.values())


def delete_experiment(exp_id):
    conn = get_connection()
    cur = conn.cursor()
    try:
        cur.execute("DELETE FROM metrics WHERE experiment_id = %s", (exp_id,))
        cur.execute("DELETE FROM experiments WHERE id = %s", (exp_id,))
        conn.commit()
    except psycopg2.Error:
        conn.rollback()
        raise
    finally:
        cur.close()
        conn.close()


if __name__ == "__main__":
    create_tables()
