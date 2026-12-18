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


MIGRATIONS = [
    [
        """CREATE TABLE IF NOT EXISTS users (
                    id SERIAL PRIMARY KEY,
                    username TEXT UNIQUE NOT NULL,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL CHECK (role IN ('user', 'admin')),
                    can_run_code BOOLEAN DEFAULT FALSE
                    )""",
        """CREATE TABLE IF NOT EXISTS experiments (
            id SERIAL PRIMARY KEY,
            model_name TEXT,
            created_at TIMESTAMP DEFAULT NOW()
        )""",
        """CREATE TABLE IF NOT EXISTS metrics (
            id SERIAL PRIMARY KEY,
            experiment_id INTEGER REFERENCES experiments(id),
            metric_name TEXT,
            value REAL
        )""",
    ],

    [
        "ALTER TABLE experiments ADD COLUMN IF NOT EXISTS user_id INTEGER REFERENCES users(id) ON DELETE SET NULL",
    ],

    [
        """CREATE TABLE IF NOT EXISTS cabinets (
            id SERIAL PRIMARY KEY,
            name TEXT NOT NULL,
            owner_id INTEGER REFERENCES users(id),
            join_code TEXT UNIQUE NOT NULL
        )""",
        "ALTER TABLE users ADD COLUMN IF NOT EXISTS cabinet_id "
                    "INTEGER REFERENCES cabinets(id) ON DELETE SET NULL",
    ],
]

def create_tables():
    conn = get_connection()
    cur = conn.cursor()
    try:
        cur.execute("CREATE TABLE IF NOT EXISTS schema_version (version INTEGER NOT NULL)")
        cur.execute("SELECT version FROM schema_version")
        row = cur.fetchone()
        if row is None:
            cur.execute("INSERT INTO schema_version (version) VALUES (0)")
            current = 0
        else:
            current = row[0]
        for number, statements in enumerate(MIGRATIONS, start=1):
            if number <= current:
                continue
            for sql in statements:
                cur.execute(sql)
            cur.execute("UPDATE schema_version SET version = %s", (number,))
            logger.info("Применена миграция %s", number)
        conn.commit()
    except psycopg2.Error as err:
        conn.rollback()
        logger.error("Не удалось применить миграции: %s", err.diag.message_primary)
        raise
    finally:
        cur.close()
        conn.close()


def save_experiment(model_name, metrics, user_id):
    conn = get_connection()
    cur = conn.cursor()
    try:
        if not isinstance(metrics, dict):
            raise TypeError("Вы должны вставить словарь вторым аргументом")
        cur.execute(
            "INSERT INTO experiments (model_name, user_id) VALUES (%s, %s) RETURNING id", (model_name, user_id)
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


def load_experiments(user_id=None, admin_id=None):
    conn = get_connection()
    cur = conn.cursor()
    try:
        query = """SELECT e.id, e.model_name, e.created_at, m.metric_name, m.value, u.username
                   FROM experiments e
                   LEFT JOIN metrics m ON m.experiment_id = e.id
                   LEFT JOIN users u ON u.id = e.user_id"""
        params = ()
        if user_id is not None:
            query += " WHERE e.user_id = %s"
            params = (user_id,)
        elif admin_id is not None:
            query += (" WHERE u.cabinet_id IN (SELECT id FROM cabinets WHERE owner_id = %s)"
                      " OR e.user_id = %s")
            params = (admin_id, admin_id)
        query += " ORDER BY e.id DESC"
        cur.execute(query, params)
        rows = cur.fetchall()
    except psycopg2.OperationalError as err:
        logger.error("Связь с базой потеряна при загрузке истории: %s", err)
        raise
    except psycopg2.Error as err:
        logger.error("Не удалось загрузить историю: %s", err.diag.message_primary)
        raise
    finally:
        cur.close()
        conn.close()

    experiments = {}
    for exp_id, model_name, created_at, metric_name, value, username in rows:
        if exp_id not in experiments:
            experiments[exp_id] = {
                "id": exp_id,
                "model_name": model_name,
                "created_at": created_at,
                "metrics": {},
                "username": username,
            }
        if metric_name is not None:
            experiments[exp_id]["metrics"][metric_name] = value
    return list(experiments.values())


def delete_experiment(exp_id, user_id=None):
    conn = get_connection()
    cur = conn.cursor()
    try:
        if user_id is not None:
            cur.execute("SELECT 1 FROM experiments WHERE id = %s AND user_id = %s", (exp_id, user_id))
            if cur.fetchone() is None:
                return False  # чужой запуск или его нет - ничего не удаляем
        cur.execute("DELETE FROM metrics WHERE experiment_id = %s", (exp_id,))
        cur.execute("DELETE FROM experiments WHERE id = %s", (exp_id,))
        conn.commit()
        return True
    except psycopg2.Error as err:
        conn.rollback()
        logger.error("Не удалось удалить запуск %s: %s", exp_id, err.diag.message_primary)
        raise
    finally:
        cur.close()
        conn.close()


def has_users():
    conn = get_connection()
    cur = conn.cursor()
    try:
        cur.execute("SELECT EXISTS (SELECT 1 FROM users)")
        return cur.fetchone()[0]
    except psycopg2.OperationalError as err:
        logger.error("Связь с базой потеряна при проверке пользователей: %s", err)
        raise
    except psycopg2.Error as err:
        logger.error("Не удалось проверить пользователей: %s", err)
        raise
    finally:
        cur.close()
        conn.close()


def create_user(username, password_hash, role):
    conn = get_connection()
    cur = conn.cursor()
    try:
        cur.execute(
            "INSERT INTO users (username, password_hash, role) VALUES (%s, %s, %s) RETURNING id",
            (username, password_hash, role),
        )
        user_id = cur.fetchone()[0]
        conn.commit()
        logger.info("Создан пользователь %s с ролью %s", username, role)
        return user_id
    except psycopg2.IntegrityError as err:
        conn.rollback()
        logger.error("Не удалось создать пользователя %s: %s", username, err.diag.message_primary)
        raise
    except psycopg2.Error as err:
        conn.rollback()
        logger.error("Ошибка базы при создании пользователя: %s", err)
        raise
    finally:
        cur.close()
        conn.close()

def create_cabinet(name, owner_id, join_code):
    conn = get_connection()
    cur = conn.cursor()
    try:
        cur.execute(
            "INSERT INTO cabinets (name, owner_id, join_code) VALUES (%s, %s, %s) RETURNING id",
            (name, owner_id, join_code),
        )
        cabinet_id = cur.fetchone()[0]
        conn.commit()
        return cabinet_id
    except psycopg2.IntegrityError as err:
        conn.rollback()
        logger.error("Не удалось создать кабинет %s: %s", name, err.diag.message_primary)
        raise
    except psycopg2.Error as err:
        conn.rollback()
        logger.error("Ошибка базы при создании кабинета %s: %s", name, err.diag.message_primary)
        raise
    finally:
        cur.close()
        conn.close()

def get_user(username):
    conn = get_connection()
    cur = conn.cursor()
    try:
        cur.execute(
            "SELECT id, username, password_hash, role, can_run_code FROM users WHERE username = %s",
            (username,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return {"id": row[0], "username": row[1], "password_hash": row[2],
                "role": row[3], "can_run_code": row[4]}
    except psycopg2.OperationalError as err:
        logger.error("Связь с базой потеряна при поиске пользователя: %s", err.diag.message_primary)
        raise
    except psycopg2.Error as err:
        logger.error("Не удалось найти пользователя %s: %s", username, err.diag.message_primary)
        raise
    finally:
        cur.close()
        conn.close()


def get_cabinet_by_code(code):
    conn = get_connection()
    cur = conn.cursor()
    try:
        cur.execute(
            "SELECT id, name, owner_id, join_code FROM cabinets WHERE join_code = %s",
            (code,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return {"id": row[0], "name": row[1], "owner_id": row[2],
                "join_code": row[3]}
    except psycopg2.OperationalError as err:
        logger.error("Связь с базой потеряна при поиске кабинета: %s", err.diag.message_primary)
        raise
    except psycopg2.Error as err:
        logger.error("Не удалось найти кабинет по коду: %s", err.diag.message_primary)
        raise
    finally:
        cur.close()
        conn.close()


def join_cabinet(user_id, cabinet_id):
    conn = get_connection()
    cur = conn.cursor()
    try:
        cur.execute(
            "UPDATE users SET cabinet_id = %s WHERE id = %s",
            (cabinet_id, user_id,),
        )
        conn.commit()
        return cur.rowcount == 1
    except psycopg2.IntegrityError as err:
        conn.rollback()
        logger.error("Не удалось добавить пользователя %s в кабинет %s: %s",
                     user_id, cabinet_id, err.diag.message_primary)
        raise
    except psycopg2.Error as err:
        conn.rollback()
        logger.error("Ошибка базы при вступлении в кабинет: %s", err.diag.message_primary)
        raise
    finally:
        cur.close()
        conn.close()

def list_cabinets(owner_id):
    conn = get_connection()
    cur = conn.cursor()
    try:
        cur.execute(
            """SELECT c.id, c.name, c.join_code, COUNT(u.id)
               FROM cabinets c
               LEFT JOIN users u ON u.cabinet_id = c.id
               WHERE c.owner_id = %s
               GROUP BY c.id
               ORDER BY c.name""",
            (owner_id,),
        )
        rows = cur.fetchall()
        cabinets = []
        for row in rows:
            cabinets.append({"id": row[0], "name": row[1], "join_code": row[2], "members": row[3]})
        return cabinets
    except psycopg2.OperationalError as err:
        logger.error("Связь с базой потеряна при загрузке кабинетов: %s", err.diag.message_primary)
        raise
    except psycopg2.Error as err:
        logger.error("Не удалось загрузить кабинеты: %s", err.diag.message_primary)
        raise
    finally:
        cur.close()
        conn.close()


def set_password(user_id, password_hash):
    conn = get_connection()
    cur = conn.cursor()
    try:
        cur.execute("UPDATE users SET password_hash = %s WHERE id = %s",(password_hash, user_id,),)
        conn.commit()
        return cur.rowcount == 1
    except psycopg2.Error as err:
        conn.rollback()
        logger.error("Не удалось сменить пароль пользователю %s: %s", user_id, err.diag.message_primary)
        raise
    finally:
        cur.close()
        conn.close()


def list_users(owner_id):
    conn = get_connection()
    cur = conn.cursor()
    try:
        cur.execute("SELECT u.id, u.username, u.role, u.can_run_code, c.name FROM users u "
                    "JOIN cabinets c ON u.cabinet_id = c.id WHERE c.owner_id = %s ORDER BY u.username", (owner_id,),)
        rows = cur.fetchall()
        users = []
        for row in rows:
            users.append({"id": row[0], "username": row[1], "role": row[2], "can_run_code": row[3], "cabinet": row[4]})
        return users
    except psycopg2.OperationalError as err:
        logger.error("Связь с базой потеряна при загрузке учеников: %s", err.diag.message_primary)
        raise
    except psycopg2.Error as err:
        logger.error("Не удалось загрузить учеников: %s", err.diag.message_primary)
        raise
    finally:
        cur.close()
        conn.close()


if __name__ == "__main__":
    create_tables()