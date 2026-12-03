import os

DB_CONFIG = {
    "host": os.getenv("MYSQL_HOST", "localhost"),
    "port": int(os.getenv("MYSQL_PORT", "3306")),
    "user": os.getenv("MYSQL_USER", "root"),
    "password": os.getenv("MYSQL_PASSWORD", ""),
    "database": os.getenv("MYSQL_DB", "clinica_metabolica"),
    "charset": "utf8mb4",
}

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
IMG_DIR = os.path.join(BASE_DIR, "static", "img")
CSV_PIMA = os.path.join(BASE_DIR, "data", "pima.csv")

FEATURES = ["edad", "bmi", "glucosa", "presion_arterial"]

# Rangos reales aceptados en el formulario (min, max)
RANGOS = {
    "edad": (18, 90),
    "bmi": (12.0, 60.0),
    "glucosa": (50.0, 300.0),
    "presion_arterial": (40.0, 140.0),
}
