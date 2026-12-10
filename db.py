import psycopg2

from config import DB_PARAMS


def get_connection():
    try:
        return psycopg2.connect(**DB_PARAMS)

    except psycopg2.OperationalError as err:
        raise psycopg2.OperationalError(f"возникла проблема с подключением к базе данных: {err}")

    except psycopg2.Error as err:
        raise psycopg2.Error(f"возникла проблема с базой данных: {err}")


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
        raise psycopg2.IntegrityError(f"нарушена связь между таблицами: {err}")

    except psycopg2.ProgrammingError as err:
        raise psycopg2.ProgrammingError(f"Произошла ошибка в SQL: {err}")

    except psycopg2.Error as err:
        conn.rollback()
        raise psycopg2.Error(f"Произошла ошибка Базы Данных: {err}")

    finally:
        cur.close()
        conn.close()


if __name__ == "__main__":
    create_tables()
