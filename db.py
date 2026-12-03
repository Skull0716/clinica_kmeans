try:
    import pymysql
    from pymysql import MySQLError
except ImportError:  # pragma: no cover - permite ejecutar pruebas o --sin-mysql sin PyMySQL
    pymysql = None

    class MySQLError(Exception):
        pass


from config import DB_CONFIG, SCHEMA_SQL


class DatabaseUnavailableError(RuntimeError):
    """Error unificado cuando PyMySQL no está instalado o MySQL no responde."""


def get_conn(with_db=True):
    if pymysql is None:
        raise DatabaseUnavailableError(
            "PyMySQL no está instalado. Ejecuta: pip install -r requirements.txt"
        )
    cfg = dict(DB_CONFIG)
    if not with_db:
        cfg.pop("database")
    try:
        return pymysql.connect(cursorclass=pymysql.cursors.DictCursor, **cfg)
    except MySQLError as exc:
        raise DatabaseUnavailableError(f"No se pudo conectar a MySQL: {exc}") from exc


def init_schema():
    """Crea la base, tablas y aplica migraciones ligeras compatibles si faltan columnas."""
    with open(SCHEMA_SQL, encoding="utf-8") as f:
        statements = [s.strip() for s in f.read().split(";") if s.strip()]

    conn = get_conn(with_db=False)
    try:
        with conn.cursor() as cur:
            for st in statements:
                lineas = [ln for ln in st.splitlines() if not ln.strip().startswith("--")]
                sql = "\n".join(lineas).strip()
                if sql:
                    cur.execute(sql)

            # Migración segura para instalaciones previas sin la columna `folio`
            cur.execute(
                """SELECT COUNT(*) AS n
                   FROM information_schema.COLUMNS
                   WHERE TABLE_SCHEMA = %s
                     AND TABLE_NAME = 'historial_segmentacion'
                     AND COLUMN_NAME = 'folio'""",
                (DB_CONFIG["database"],),
            )
            if cur.fetchone()["n"] == 0:
                cur.execute(
                    "ALTER TABLE historial_segmentacion "
                    "ADD COLUMN folio VARCHAR(40) NULL DEFAULT NULL AFTER id"
                )
        conn.commit()
    except MySQLError as exc:
        raise DatabaseUnavailableError(f"Error al inicializar el esquema MySQL: {exc}") from exc
    finally:
        conn.close()
