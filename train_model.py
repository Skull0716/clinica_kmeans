"""
Entrenamiento no supervisado: Perfilamiento Metabólico Preventivo.
Pasos: limpieza -> MySQL -> escalado -> codo + silueta -> K-Means -> joblib -> PCA.
Uso:  python train_model.py            (carga a MySQL y entrena)
      python train_model.py --sin-mysql (solo entrena, útil para pruebas)
"""
import json, os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from config import CSV_PIMA, FEATURES, IMG_DIR, MODELS_DIR
import db

K_FINAL = 4          # perfiles de negocio definidos en el proyecto
RANDOM_STATE = 42
TEAL, INK = "#0F5C63", "#16282B"
COLORS = ["#2E9C7A", "#E0A526", "#D9622B", "#B3261E"]

PERFILES = {
    "Metabolismo Óptimo": {
        "descripcion": "Población joven con indicadores metabólicos dentro de rangos saludables.",
        "nivel": "Seguimiento rutinario",
        "recomendaciones": [
            "Mantener 150 minutos semanales de actividad física moderada.",
            "Conservar una alimentación variada, rica en fibra y baja en azúcares añadidos.",
            "Repetir tamizaje de glucosa y presión arterial una vez al año.",
        ],
    },
    "Resistencia Glucémica Temprana": {
        "descripcion": "Adultos con glucosa elevada sin otros marcadores graves: posible resistencia a la insulina inicial.",
        "nivel": "Seguimiento preventivo",
        "recomendaciones": [
            "Reducir bebidas azucaradas y harinas refinadas; priorizar carbohidratos de bajo índice glucémico.",
            "Caminar 30 minutos después de las comidas principales.",
            "Solicitar glucosa en ayunas y hemoglobina glucosilada (HbA1c) cada 6 meses.",
        ],
    },
    "Riesgo Hipertensivo y Sobrepeso": {
        "descripcion": "Perfil con presión arterial y BMI elevados que aumenta el riesgo cardiovascular.",
        "nivel": "Seguimiento reforzado",
        "recomendaciones": [
            "Disminuir el consumo de sodio (menos de 5 g de sal al día) y alimentos ultraprocesados.",
            "Plan de reducción gradual de peso (5–10 % en 6 meses) con acompañamiento nutricional.",
            "Medir la presión arterial en casa y registrar las lecturas semanalmente.",
        ],
    },
    "Seguimiento Prioritario": {
        "descripcion": "Combinación de edad avanzada con glucosa, presión y BMI altos: mayor riesgo metabólico global.",
        "nivel": "Seguimiento prioritario",
        "recomendaciones": [
            "Agendar valoración médica integral en las próximas semanas.",
            "Evaluación de perfil lipídico, función renal y electrocardiograma.",
            "Plan conjunto de nutrición, actividad física supervisada y control mensual.",
        ],
    },
}


def limpiar(df):
    df = df.drop(columns=["outcome"])            # aprendizaje 100 % no supervisado
    df = df.rename(columns={"edad": "edad"})
    df = df[FEATURES].copy()
    # ceros biológicamente imposibles -> NaN -> mediana
    for c in ["glucosa", "presion_arterial", "bmi"]:
        df[c] = df[c].replace(0, np.nan)
    n_nulos = int(df.isna().sum().sum())
    df = df.fillna(df.median())
    # atípicos por rango intercuartílico (1.5 * IQR)
    antes = len(df)
    q1, q3 = df.quantile(0.25), df.quantile(0.75)
    iqr = q3 - q1
    mask = ~((df < (q1 - 1.5 * iqr)) | (df > (q3 + 1.5 * iqr))).any(axis=1)
    df = df[mask].reset_index(drop=True)
    print(f"Nulos/ceros imputados: {n_nulos} | atípicos eliminados: {antes - len(df)} | filas finales: {len(df)}")
    return df


def cargar_mysql(df):
    db.init_schema()
    conn = db.get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("TRUNCATE TABLE dataset_historico")
            cur.executemany(
                "INSERT INTO dataset_historico (edad,bmi,glucosa,presion_arterial) VALUES (%s,%s,%s,%s)",
                [tuple(float(v) for v in r) for r in df[FEATURES].itertuples(index=False)],
            )
        conn.commit()
        print(f"{len(df)} registros cargados en MySQL (dataset_historico).")
    finally:
        conn.close()


def leer_desde_mysql():
    conn = db.get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT edad,bmi,glucosa,presion_arterial FROM dataset_historico")
            return pd.DataFrame(cur.fetchall(), dtype=float)[FEATURES]
    finally:
        conn.close()


def justificar_k(X, rango=range(2, 11)):
    inercias, siluetas = [], []
    for k in rango:
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X)
        inercias.append(km.inertia_)
        siluetas.append(silhouette_score(X, km.labels_))
    ks = list(rango)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].plot(ks, inercias, "o-", color=TEAL, lw=2)
    ax[0].axvline(K_FINAL, color="#B3261E", ls="--", lw=1)
    ax[0].set(title="Método del Codo (inercia)", xlabel="Número de clústeres (k)", ylabel="Inercia")
    ax[1].plot(ks, siluetas, "s-", color=TEAL, lw=2)
    ax[1].axvline(K_FINAL, color="#B3261E", ls="--", lw=1)
    ax[1].set(title="Coeficiente de Silueta", xlabel="Número de clústeres (k)", ylabel="Silueta promedio")
    for a in ax:
        a.grid(alpha=.25); a.set_xticks(ks)
    fig.tight_layout()
    fig.savefig(os.path.join(IMG_DIR, "codo_silueta.png"), dpi=150)
    plt.close(fig)
    tabla = [{"k": k, "inercia": round(i, 2), "silueta": round(s, 4)} for k, i, s in zip(ks, inercias, siluetas)]
    print("\n k | inercia | silueta")
    for t in tabla:
        print(f"{t['k']:>2} | {t['inercia']:>8} | {t['silueta']}")
    return tabla


def nombrar_clusters(centros_z):
    """Asigna cada clúster a un perfil clínico comparando sus centroides (en z-scores)."""
    edad, bmi, glu, pa = centros_z.T
    nombres = list(PERFILES)
    score = np.vstack([
        -(edad + bmi + glu + pa),         # Óptimo: todo bajo
        glu - 0.4 * (pa + bmi),           # Resistencia glucémica: glucosa dominante
        pa + bmi - 0.4 * glu,             # Hipertensivo/sobrepeso: PA + BMI
        edad + bmi + glu + pa,            # Prioritario: todo alto
    ])                                    # filas = perfiles, columnas = clústeres
    perfil_idx, cluster_idx = linear_sum_assignment(-score)
    return {int(c): nombres[p] for p, c in zip(perfil_idx, cluster_idx)}


def main():
    sin_mysql = "--sin-mysql" in sys.argv
    os.makedirs(MODELS_DIR, exist_ok=True); os.makedirs(IMG_DIR, exist_ok=True)

    cols = ["embarazos", "glucosa", "presion_arterial", "pliegue", "insulina", "bmi", "pedigri", "edad", "outcome"]
    crudo = pd.read_csv(CSV_PIMA, header=None, names=cols)
    df = limpiar(crudo)

    if sin_mysql:
        datos = df
    else:
        cargar_mysql(df)
        datos = leer_desde_mysql()

    scaler = StandardScaler()
    X = scaler.fit_transform(datos[FEATURES])

    tabla_k = justificar_k(X)

    modelo = KMeans(n_clusters=K_FINAL, n_init=20, random_state=RANDOM_STATE).fit(X)
    sil = silhouette_score(X, modelo.labels_)
    print(f"\nModelo final k={K_FINAL} | silueta={sil:.4f} | inercia={modelo.inertia_:.2f}")

    mapa = nombrar_clusters(modelo.cluster_centers_)
    centros = scaler.inverse_transform(modelo.cluster_centers_)
    conteos = np.bincount(modelo.labels_, minlength=K_FINAL)

    resumen = []
    for c in range(K_FINAL):
        resumen.append({
            "cluster": c, "perfil": mapa[c], "pacientes": int(conteos[c]),
            **{f: round(float(centros[c][i]), 1) for i, f in enumerate(FEATURES)},
        })
    resumen.sort(key=lambda r: list(PERFILES).index(r["perfil"]))

    # PCA solo para visualización
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    P = pca.fit_transform(X)
    Pc = pca.transform(modelo.cluster_centers_)
    fig, ax = plt.subplots(figsize=(7.5, 5.6))
    orden = {n: i for i, n in enumerate(PERFILES)}
    for c in range(K_FINAL):
        col = COLORS[orden[mapa[c]]]
        m = modelo.labels_ == c
        ax.scatter(P[m, 0], P[m, 1], s=16, alpha=.55, color=col, label=f"{mapa[c]} (n={conteos[c]})")
        ax.scatter(Pc[c, 0], Pc[c, 1], marker="X", s=220, color=col, edgecolor=INK, lw=1.6, zorder=5)
    ax.set(xlabel=f"Componente 1 ({pca.explained_variance_ratio_[0]*100:.1f}% varianza)",
           ylabel=f"Componente 2 ({pca.explained_variance_ratio_[1]*100:.1f}% varianza)",
           title="Proyección PCA de los perfiles metabólicos (X = centroides)")
    ax.grid(alpha=.25); ax.legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(IMG_DIR, "pca_clusters.png"), dpi=150); plt.close(fig)

    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.joblib"))
    joblib.dump(modelo, os.path.join(MODELS_DIR, "modelo_kmeans.joblib"))
    with open(os.path.join(MODELS_DIR, "perfiles.json"), "w", encoding="utf-8") as f:
        json.dump({
            "mapa_clusters": {str(k): v for k, v in mapa.items()},
            "perfiles": PERFILES, "resumen": resumen, "tabla_k": tabla_k,
            "k_final": K_FINAL, "silueta_final": round(float(sil), 4),
            "inercia_final": round(float(modelo.inertia_), 2),
            "varianza_pca": [round(float(v) * 100, 1) for v in pca.explained_variance_ratio_],
            "n_registros": int(len(datos)),
        }, f, ensure_ascii=False, indent=2)

    print("\nCentroides desescalados:")
    print(pd.DataFrame(resumen).to_string(index=False))
    print("\nArchivos guardados en /models y /static/img")


if __name__ == "__main__":
    main()
