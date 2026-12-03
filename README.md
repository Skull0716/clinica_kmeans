# Perfilador Metabólico (Proyecto 2: Salud Pública, K-Means + MySQL + Flask)

Agrupa historiales biométricos sin etiquetas diagnósticas (aprendizaje 100 % no supervisado) en 4 perfiles de seguimiento preventivo y asigna a cada nuevo paciente su clúster, comparativa frente al centroide, posición en el plano PCA y recomendaciones de hábitos saludables.

## Estructura
- `config.py`         configuración centralizada (BD, rangos fisiológicos, perfiles, colores y casos de prueba)
- `schema.sql`        base `clinica_metabolica` con `dataset_historico` e `historial_segmentacion` (incluye folio anónimo opcional e índices)
- `db.py`             conexión PyMySQL, inicialización automática de esquema y migración segura
- `train_model.py`    limpieza no supervisada, carga a MySQL, escalado, métricas ($k=2..10$), K-Means, PCA 2D y exportación `joblib`
- `app.py`            Flask: validación, inferencia, proyección PCA individual, comparativa vs centroide, búsqueda/paginación y exportación CSV
- `models/`           `scaler.joblib`, `modelo_kmeans.joblib`, `pca.joblib`, `perfiles.json`
- `static/img/`       `codo_silueta.png`, `pca_clusters.png`
- `data/pima.csv`     Pima Indians Diabetes (se elimina `outcome` antes de cargar a MySQL)
- `tests/`            pruebas unitarias y de integración Flask (`unittest`)

## Ejecución
1. Tener MySQL corriendo. Si tu usuario/contraseña no son `root` / vacío:
   ```powershell
   $env:MYSQL_USER="root"
   $env:MYSQL_PASSWORD="tu_clave"
   ```
2. Instalar dependencias y entrenar:
   ```powershell
   pip install -r requirements.txt
   python train_model.py
   ```
   *(crea la base y tablas automáticamente; `--sin-mysql` permite entrenar sin MySQL para pruebas locales)*
3. Levantar la aplicación web:
   ```powershell
   python app.py
   ```
   *(usa `$env:FLASK_DEBUG="1"` si deseas recarga automática en desarrollo)*  
   Abrir http://127.0.0.1:5000

4. Ejecutar pruebas automatizadas:
   ```powershell
   python -m unittest discover -s tests -v
   ```

## Decisiones técnicas
- **Variables:** edad, BMI, glucosa en sangre y presión arterial diastólica (sin columna `outcome`).
- **Preprocesamiento:** ceros biológicamente imposibles en glucosa, presión arterial y BMI se reemplazan por `NaN` y se imputan con la mediana. Se filtran únicamente registros fuera de rangos fisiológicos extremos (consistentes con el formulario web), conservando adultos mayores y casos reales de alto riesgo.
- **Escalado y clustering:** `StandardScaler` seguido de `KMeans(n_clusters=4, n_init=20)`. Se reportan Inercia (Codo), Silueta, Davies-Bouldin y Calinski-Harabasz.
- **Etiquetado determinista:** los clústeres se asignan a los 4 perfiles de riesgo mediante asignación húngara sobre los centroides estandarizados, ordenados de menor a mayor carga metabólica (`Metabolismo Óptimo` -> `Riesgo Hipertensivo y Sobrepeso` -> `Resistencia Glucémica Temprana` -> `Seguimiento Prioritario`).
- **Visualización PCA:** `PCA(n_components=2)` se utiliza exclusivamente para proyectar los clústeres y ubicar a cada paciente evaluado en el plano 2D.
