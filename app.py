import json, os
import numpy as np
import pandas as pd
import joblib
from flask import Flask, render_template, request, redirect, url_for

from config import FEATURES, MODELS_DIR, RANGOS
import db

app = Flask(__name__)

scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.joblib"))
modelo = joblib.load(os.path.join(MODELS_DIR, "modelo_kmeans.joblib"))
with open(os.path.join(MODELS_DIR, "perfiles.json"), encoding="utf-8") as f:
    META = json.load(f)

ORDEN = ["Metabolismo Óptimo", "Resistencia Glucémica Temprana",
         "Riesgo Hipertensivo y Sobrepeso", "Seguimiento Prioritario"]
COLORES = {"Metabolismo Óptimo": "#2E9C7A", "Resistencia Glucémica Temprana": "#E0A526",
           "Riesgo Hipertensivo y Sobrepeso": "#D9622B", "Seguimiento Prioritario": "#B3261E"}

ETIQUETAS = {"edad": "Edad", "bmi": "Índice de masa corporal (BMI)",
             "glucosa": "Glucosa en sangre", "presion_arterial": "Presión arterial diastólica"}


def validar(form):
    """Devuelve (valores, errores) con validación de rangos reales."""
    valores, errores = {}, {}
    for campo in FEATURES:
        raw = (form.get(campo) or "").strip().replace(",", ".")
        lo, hi = RANGOS[campo]
        try:
            v = float(raw)
        except ValueError:
            errores[campo] = "Ingresa un número."
            continue
        if not (lo <= v <= hi):
            errores[campo] = f"El valor debe estar entre {lo:g} y {hi:g}."
        else:
            valores[campo] = v
    if "edad" in valores and valores["edad"] != int(valores["edad"]):
        errores["edad"] = "La edad debe ser un número entero."
    return valores, errores


def segmentar(valores):
    x = pd.DataFrame([[valores[f] for f in FEATURES]], columns=FEATURES)
    xs = scaler.transform(x)
    cluster = int(modelo.predict(xs)[0])
    distancia = float(np.linalg.norm(xs - modelo.cluster_centers_[cluster]))
    perfil = META["mapa_clusters"][str(cluster)]
    return cluster, perfil, distancia


def guardar(valores, cluster, perfil, distancia):
    conn = db.get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """INSERT INTO historial_segmentacion
                   (edad,bmi,glucosa,presion_arterial,cluster,perfil,distancia_centroide)
                   VALUES (%s,%s,%s,%s,%s,%s,%s)""",
                (int(valores["edad"]), valores["bmi"], valores["glucosa"],
                 valores["presion_arterial"], cluster, perfil, round(distancia, 4)))
            nuevo_id = cur.lastrowid
        conn.commit()
        return nuevo_id
    finally:
        conn.close()


def consulta_por_id(cid):
    conn = db.get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT * FROM historial_segmentacion WHERE id=%s", (cid,))
            return cur.fetchone()
    finally:
        conn.close()


def historial(limite=50):
    conn = db.get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) AS n FROM historial_segmentacion")
            total = cur.fetchone()["n"]
            cur.execute("SELECT * FROM historial_segmentacion ORDER BY id DESC LIMIT %s", (limite,))
            return cur.fetchall(), total
    finally:
        conn.close()


@app.context_processor
def globales():
    return {"ORDEN": ORDEN, "COLORES": COLORES, "RANGOS": RANGOS, "ETIQUETAS": ETIQUETAS}


@app.route("/", methods=["GET"])
def index():
    resultado = None
    cid = request.args.get("consulta", type=int)
    if cid:
        fila = consulta_por_id(cid)
        if fila:
            resultado = {**fila, **META["perfiles"][fila["perfil"]],
                         "posicion": ORDEN.index(fila["perfil"])}
    filas, total = historial()
    return render_template("index.html", resultado=resultado, filas=filas, total=total,
                           valores={}, errores={}, pagina="evaluar")


@app.route("/evaluar", methods=["POST"])
def evaluar():
    valores, errores = validar(request.form)
    if errores:
        filas, total = historial()
        return render_template("index.html", resultado=None, filas=filas, total=total,
                               valores=request.form, errores=errores, pagina="evaluar"), 400
    cluster, perfil, distancia = segmentar(valores)
    nuevo_id = guardar(valores, cluster, perfil, distancia)
    return redirect(url_for("index", consulta=nuevo_id) + "#resultado")


@app.route("/modelo")
def pagina_modelo():
    return render_template("modelo.html", meta=META, pagina="modelo")


if __name__ == "__main__":
    db.init_schema()
    app.run(debug=True)
