# Perfilador Metabólico (Proyecto 2: Salud Pública, K-Means + MySQL + Flask)

Agrupa pacientes sin etiquetas diagnósticas (aprendizaje no supervisado) en 4 perfiles
de seguimiento preventivo y asigna cada nuevo paciente a su clúster.

## Estructura
- `schema.sql`        base `clinica_metabolica` con `dataset_historico` e `historial_segmentacion`
- `train_model.py`    limpieza, carga a MySQL, escalado, codo + silueta, K-Means, PCA, joblib
- `app.py`            Flask: formulario validado, perfil, recomendaciones e historial
- `models/`           `scaler.joblib`, `modelo_kmeans.joblib`, `perfiles.json`
- `static/img/`       `codo_silueta.png`, `pca_clusters.png`
- `data/pima.csv`     Pima Indians Diabetes (se descarta la columna outcome)

## Ejecución
1. Tener MySQL corriendo. Si tu usuario/contraseña no son `root` / vacío:
   ```
   set MYSQL_USER=root
   set MYSQL_PASSWORD=tu_clave          (Linux/Mac: export ...)
   ```
2. Instalar dependencias y entrenar:
   ```
   pip install -r requirements.txt
   python train_model.py
   ```
   (crea la base y las tablas automáticamente; `--sin-mysql` entrena sin base de datos)
3. Levantar la web:
   ```
   python app.py
   ```
   Abrir http://127.0.0.1:5000

## Decisiones técnicas
- Variables: edad, BMI, glucosa y presión arterial (diastólica en Pima).
- Ceros imposibles en glucosa/presión/BMI -> NaN -> mediana; atípicos por 1.5 * IQR.
- StandardScaler antes de K-Means.
- k = 4: la silueta es mayor en k = 2 (0.273) y el codo no es marcado; se eligió k = 4
  por requerimiento de 4 perfiles clínicos (silueta 0.228). Está explicado en la página "Modelo y validación".
- Los clústeres se nombran automáticamente comparando sus centroides (asignación húngara),
  por lo que el nombre correcto se conserva aunque cambie el número de clúster al reentrenar.
