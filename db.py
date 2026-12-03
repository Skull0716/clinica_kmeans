import pymysql
from config import DB_CONFIG


def get_conn(with_db=True):
    cfg = dict(DB_CONFIG)
    if not with_db:
        cfg.pop("database")
    return pymysql.connect(cursorclass=pymysql.cursors.DictCursor, **cfg)


def init_schema():
    """Crea la base y las tablas si no existen."""
    with open("schema.sql", encoding="utf-8") as f:
        statements = [s.strip() for s in f.read().split(";") if s.strip()]
    conn = get_conn(with_db=False)
    try:
        with conn.cursor() as cur:
            for st in statements:
                cur.execute(st)
        conn.commit()
    finally:
        conn.close()
