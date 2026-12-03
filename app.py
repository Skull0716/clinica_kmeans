import csv
import io
import json
import math
import os
import re
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from flask import Flask, Response, redirect, render_template, request, url_for

from config import (
    COLORES_PERFIL,
    ETIQUETAS,
    FEATURES,
    MODELS_DIR,
    PERFILES_ORDEN,
    PRESETS,
    RANGOS,
    UNIDADES,
)
import db
from db import DatabaseUnavailableError

app = Flask(__name__)

_FOLIO_RE = re.compile(r"^[A-Za-z0-9\-_.\s]{1,40}$")
_TOLERANCIA_COMPARATIVA = {
    "edad": 3.0,
    "bmi": 1.5,
    "glucosa": 6.0,
    "presion_arterial": 4.0,
}


def cargar_artefactos():
    """Carga el scaler, K-Means, PCA y metadatos entrenados."""
    rutas = {
        "scaler": os.path.join(MODELS_DIR, "scaler.joblib"),
        "modelo": os.path.join(MODELS_DIR, "modelo_kmeans.joblib"),
        "pca": os.path.join(MODELS_DIR, "pca.joblib"),
        "meta": os.path.join(MODELS_DIR, "perfiles.json"),
    }
    faltantes = [os.path.basename(p) for p in rutas.values() if not os.path.exists(p)]
    if faltantes:
        raise FileNotFoundError(
            f"Faltan artefactos del modelo ({', '.join(faltantes)}). "
            "Ejecuta primero: python train_model.py"
        )
    scaler_obj = joblib.load(rutas["scaler"])
    modelo_obj = joblib.load(rutas["modelo"])
    pca_obj = joblib.load(rutas["pca"])
    with open(rutas["meta"], encoding="utf-8") as f:
        meta_obj = json.load(f)
    return scaler_obj, modelo_obj, pca_obj, meta_obj


scaler, modelo, pca, META = cargar_artefactos()
ORDEN = META.get("orden_perfiles", PERFILES_ORDEN)
COLORES = META.get("colores", COLORES_PERFIL)
CENTROIDES_POR_PERFIL = {r["perfil"]: r for r in META["resumen"]}

_db_inicializada = False


def ensure_db():
    """Inicializa el esquema MySQL una sola vez (compatible con `flask run` y WSGI)."""
    global _db_inicializada
    if _db_inicializada:
        return
    db.init_schema()
    _db_inicializada = True


def validar(form):
    """Devuelve (valores, errores) con validación de rangos fisiológicos y folio opcional."""
    valores, errores = {}, {}

    folio_raw = " ".join((form.get("folio") or "").strip().split())
    if folio_raw:
        if len(folio_raw) > 40:
            errores["folio"] = "El folio no puede superar 40 caracteres."
        elif not _FOLIO_RE.match(folio_raw):
            errores["folio"] = "Usa solo letras, números, espacios, guiones o puntos."
        else:
            valores["folio"] = folio_raw
    else:
        valores["folio"] = None

    for campo in FEATURES:
        raw = (form.get(campo) or "").strip().replace(",", ".")
        lo, hi = RANGOS[campo]
        if not raw:
            errores[campo] = "Este campo es obligatorio."
            continue
        try:
            v = float(raw)
        except ValueError:
            errores[campo] = "Ingresa un número válido."
            continue
        if not math.isfinite(v) or not (lo <= v <= hi):
            errores[campo] = f"El valor debe estar entre {lo:g} y {hi:g}."
        else:
            valores[campo] = v

    if "edad" in valores and not valores["edad"].is_integer():
        errores["edad"] = "La edad debe ser un número entero."
    return valores, errores


def proyectar_pca(valores):
    """Proyecta un registro al espacio 2D de PCA usando el mismo scaler del modelo."""
    x = pd.DataFrame([[float(valores[f]) for f in FEATURES]], columns=FEATURES)
    xs = scaler.transform(x)
    coords = pca.transform(xs)[0]
    return {"x": round(float(coords[0]), 3), "y": round(float(coords[1]), 3)}


def comparativa_centroide(valores, perfil):
    """Compara los biomarcadores del paciente contra los promedios de su centroide."""
    centroide = CENTROIDES_POR_PERFIL.get(perfil)
    if not centroide:
        return []
    filas = []
    for f in FEATURES:
        val_pac = float(valores[f])
        val_cen = float(centroide[f])
        diff = round(val_pac - val_cen, 1)
        tol = _TOLERANCIA_COMPARATIVA[f]
        if diff > tol:
            estado = "arriba"
            texto_estado = "Por encima del perfil"
        elif diff < -tol:
            estado = "abajo"
            texto_estado = "Por debajo del perfil"
        else:
            estado = "similar"
            texto_estado = "Cercano al promedio"
        filas.append({
            "campo": f,
            "etiqueta": ETIQUETAS[f],
            "unidad": UNIDADES[f],
            "paciente": int(val_pac) if f == "edad" else round(val_pac, 1),
            "centroide": val_cen,
            "diferencia": diff,
            "estado": estado,
            "texto_estado": texto_estado,
        })
    return filas


def segmentar(valores):
    """Asigna clúster, perfil clínico, distancia al centroide y proyección PCA 2D."""
    x = pd.DataFrame([[float(valores[f]) for f in FEATURES]], columns=FEATURES)
    xs = scaler.transform(x)
    cluster = int(modelo.predict(xs)[0])
    distancia = float(np.linalg.norm(xs - modelo.cluster_centers_[cluster]))
    perfil = META["mapa_clusters"][str(cluster)]
    coords_pca = pca.transform(xs)[0]
    pca_point = {"x": round(float(coords_pca[0]), 3), "y": round(float(coords_pca[1]), 3)}
    return cluster, perfil, distancia, pca_point


def enriquecer_resultado(fila, pca_point=None):
    """Adjunta descripción, recomendaciones, comparativa vs centroide y punto PCA."""
    perfil = fila["perfil"]
    meta_perfil = META["perfiles"].get(
        perfil,
        {"descripcion": "", "nivel": perfil, "recomendaciones": []},
    )
    posicion = ORDEN.index(perfil) if perfil in ORDEN else 0
    return {
        **fila,
        **meta_perfil,
        "posicion": posicion,
        "pca": pca_point or proyectar_pca(fila),
        "comparativa": comparativa_centroide(fila, perfil),
    }


def guardar(valores, cluster, perfil, distancia):
    ensure_db()
    conn = db.get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """INSERT INTO historial_segmentacion
                   (folio,edad,bmi,glucosa,presion_arterial,cluster,perfil,distancia_centroide)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s)""",
                (
                    valores.get("folio"),
                    int(valores["edad"]),
                    valores["bmi"],
                    valores["glucosa"],
                    valores["presion_arterial"],
                    cluster,
                    perfil,
                    round(distancia, 4),
                ),
            )
            nuevo_id = cur.lastrowid
        conn.commit()
        return nuevo_id
    finally:
        conn.close()


def consulta_por_id(cid):
    ensure_db()
    conn = db.get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT * FROM historial_segmentacion WHERE id=%s", (cid,))
            return cur.fetchone()
    finally:
        conn.close()


def _construir_filtro_sql(q="", perfil_filtro=""):
    clausulas, params = [], []
    if perfil_filtro and perfil_filtro in ORDEN:
        clausulas.append("perfil = %s")
        params.append(perfil_filtro)
    q_limpio = (q or "").strip()
    if q_limpio:
        like = f"%{q_limpio}%"
        clausulas.append(
            "(COALESCE(folio, '') LIKE %s OR perfil LIKE %s "
            "OR CAST(id AS CHAR) LIKE %s "
            "OR DATE_FORMAT(fecha, '%%d/%%m/%%Y %%H:%%i') LIKE %s)"
        )
        params.extend([like, like, like, like])
    where_sql = (" WHERE " + " AND ".join(clausulas)) if clausulas else ""
    return where_sql, params


def historial(limite=20, pagina=1, q="", perfil_filtro=""):
    ensure_db()
    pagina = max(1, int(pagina))
    offset = (pagina - 1) * limite
    where_sql, params = _construir_filtro_sql(q, perfil_filtro)

    conn = db.get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) AS n FROM historial_segmentacion")
            total = int(cur.fetchone()["n"])

            cur.execute(f"SELECT COUNT(*) AS n FROM historial_segmentacion{where_sql}", params)
            total_filtrado = int(cur.fetchone()["n"])

            total_paginas = max(1, math.ceil(total_filtrado / limite))
            if pagina > total_paginas:
                pagina = total_paginas
                offset = (pagina - 1) * limite

            cur.execute(
                f"SELECT * FROM historial_segmentacion{where_sql} "
                "ORDER BY id DESC LIMIT %s OFFSET %s",
                [*params, limite, offset],
            )
            filas = cur.fetchall()
            return {
                "filas": filas,
                "total": total,
                "total_filtrado": total_filtrado,
                "pagina": pagina,
                "total_paginas": total_paginas,
                "limite": limite,
            }
    finally:
        conn.close()


def cargar_historial_seguro(pagina=1, q="", perfil_filtro=""):
    try:
        return historial(pagina=pagina, q=q, perfil_filtro=perfil_filtro), None
    except DatabaseUnavailableError as exc:
        vacio = {
            "filas": [],
            "total": 0,
            "total_filtrado": 0,
            "pagina": 1,
            "total_paginas": 1,
            "limite": 20,
        }
        return vacio, str(exc)


@app.context_processor
def globales():
    return {
        "ORDEN": ORDEN,
        "COLORES": COLORES,
        "RANGOS": RANGOS,
        "ETIQUETAS": ETIQUETAS,
        "UNIDADES": UNIDADES,
        "PRESETS": PRESETS,
        "PCA_META": {
            "centroides": META.get("pca_centroides", []),
            "limites": META.get("pca_limites", {}),
            "puntos": META.get("pca_puntos", []),
            "varianza": META.get("varianza_pca", [0, 0]),
            "orden": ORDEN,
            "colores": [COLORES[p] for p in ORDEN],
        },
    }


@app.route("/", methods=["GET"])
def index():
    q = (request.args.get("q") or "").strip()
    perfil_filtro = (request.args.get("perfil") or "").strip()
    pagina_hist = request.args.get("page", default=1, type=int) or 1

    resultado = None
    db_error = None
    cid = request.args.get("consulta", type=int)
    if cid:
        try:
            fila = consulta_por_id(cid)
            if fila:
                resultado = enriquecer_resultado(fila)
        except DatabaseUnavailableError as exc:
            db_error = str(exc)

    hist, err_hist = cargar_historial_seguro(
        pagina=pagina_hist, q=q, perfil_filtro=perfil_filtro
    )
    db_error = db_error or err_hist

    return render_template(
        "index.html",
        resultado=resultado,
        hist=hist,
        q=q,
        perfil_filtro=perfil_filtro,
        valores={},
        errores={},
        db_error=db_error,
        pagina="evaluar",
    )


@app.route("/evaluar", methods=["POST"])
def evaluar():
    valores, errores = validar(request.form)
    if errores:
        hist, db_error = cargar_historial_seguro()
        return (
            render_template(
                "index.html",
                resultado=None,
                hist=hist,
                q="",
                perfil_filtro="",
                valores=request.form,
                errores=errores,
                db_error=db_error,
                pagina="evaluar",
            ),
            400,
        )

    cluster, perfil, distancia, pca_point = segmentar(valores)
    try:
        nuevo_id = guardar(valores, cluster, perfil, distancia)
        return redirect(url_for("index", consulta=nuevo_id) + "#resultado")
    except DatabaseUnavailableError as exc:
        # Degradación elegante: muestra el perfil calculado aunque MySQL no esté disponible
        fila_temporal = {
            "id": None,
            "folio": valores.get("folio"),
            "edad": int(valores["edad"]),
            "bmi": valores["bmi"],
            "glucosa": valores["glucosa"],
            "presion_arterial": valores["presion_arterial"],
            "cluster": cluster,
            "perfil": perfil,
            "distancia_centroide": round(distancia, 4),
            "fecha": datetime.now(),
            "sin_guardar": True,
        }
        hist_vacio = {
            "filas": [],
            "total": 0,
            "total_filtrado": 0,
            "pagina": 1,
            "total_paginas": 1,
            "limite": 20,
        }
        return render_template(
            "index.html",
            resultado=enriquecer_resultado(fila_temporal, pca_point=pca_point),
            hist=hist_vacio,
            q="",
            perfil_filtro="",
            valores=request.form,
            errores={},
            db_error=f"Perfil calculado, pero no se pudo guardar en MySQL. {exc}",
            pagina="evaluar",
        )


@app.route("/historial/exportar", methods=["GET"])
def exportar_historial():
    q = (request.args.get("q") or "").strip()
    perfil_filtro = (request.args.get("perfil") or "").strip()
    where_sql, params = _construir_filtro_sql(q, perfil_filtro)

    try:
        ensure_db()
        conn = db.get_conn()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    f"SELECT id, folio, fecha, edad, bmi, glucosa, presion_arterial, "
                    f"cluster, perfil, distancia_centroide "
                    f"FROM historial_segmentacion{where_sql} ORDER BY id DESC",
                    params,
                )
                filas = cur.fetchall()
        finally:
            conn.close()
    except DatabaseUnavailableError as exc:
        return Response(f"No se pudo exportar el historial: {exc}", status=503, mimetype="text/plain")

    buffer = io.StringIO()
    buffer.write("\ufeff")  # BOM UTF-8 para compatibilidad con Excel en español
    writer = csv.writer(buffer)
    writer.writerow([
        "ID", "Folio", "Fecha", "Edad", "BMI", "Glucosa",
        "Presion_Diastolica", "Cluster", "Perfil", "Distancia_Centroide",
    ])
    for f in filas:
        fecha_txt = f["fecha"].strftime("%Y-%m-%d %H:%M:%S") if hasattr(f["fecha"], "strftime") else str(f["fecha"])
        writer.writerow([
            f["id"],
            f.get("folio") or "",
            fecha_txt,
            f["edad"],
            f["bmi"],
            f["glucosa"],
            f["presion_arterial"],
            f["cluster"],
            f["perfil"],
            f["distancia_centroide"],
        ])

    return Response(
        buffer.getvalue(),
        mimetype="text/csv; charset=utf-8",
        headers={"Content-Disposition": "attachment; filename=historial_metabolico.csv"},
    )


@app.route("/modelo")
def pagina_modelo():
    return render_template("modelo.html", meta=META, pagina="modelo")


if __name__ == "__main__":
    try:
        ensure_db()
    except DatabaseUnavailableError as exc:
        print(f"[AVISO] MySQL no disponible al iniciar: {exc}")
    debug_mode = os.getenv("FLASK_DEBUG", "0").lower() in ("1", "true", "yes")
    app.run(debug=debug_mode)
