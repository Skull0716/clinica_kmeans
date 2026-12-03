import os
import sys
import unittest
from datetime import datetime
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import app as web_app
import config
from db import DatabaseUnavailableError
import train_model


class TestPreprocesamientoYModelo(unittest.TestCase):
    def test_limpiar_elimina_outcome_imputa_ceros_y_filtra_extremos(self):
        df = pd.DataFrame({
            "edad": [25, 45, 72, 30, 35],
            "bmi": [24.0, 0.0, 29.0, 32.0, 75.0],            # 1 cero + 1 extremo (>60)
            "glucosa": [100.0, 120.0, 0.0, 140.0, 110.0],    # 1 cero
            "presion_arterial": [70.0, 80.0, 76.0, 0.0, 72.0],  # 1 cero
            "outcome": [0, 1, 1, 0, 1],
        })
        limpio, stats = train_model.limpiar(df)

        self.assertNotIn("outcome", limpio.columns)
        self.assertEqual(list(limpio.columns), config.FEATURES)
        self.assertEqual(stats["ceros_imputados"], {"glucosa": 1, "presion_arterial": 1, "bmi": 1})
        self.assertEqual(stats["total_ceros_imputados"], 3)
        self.assertEqual(stats["fuera_rango_eliminados"], 1)  # solo BMI=75
        self.assertEqual(len(limpio), 4)
        self.assertIn(72, limpio["edad"].values)  # adulto mayor preservado
        self.assertFalse((limpio[["glucosa", "presion_arterial", "bmi"]] == 0).any().any())

    def test_nombrar_clusters_invariante_a_permutaciones(self):
        # Centroides sintéticos en z-scores: [edad, bmi, glucosa, pa]
        centros_base = np.array([
            [-0.9, -0.8, -0.7, -1.0],   # Metabolismo Óptimo
            [-0.2,  0.5, -0.6,  0.6],   # Riesgo Hipertensivo y Sobrepeso
            [ 1.6, -0.2,  0.5,  0.7],   # Resistencia Glucémica Temprana
            [ 0.1,  1.2,  1.5,  0.4],   # Seguimiento Prioritario
        ])
        perm = [2, 0, 3, 1]
        mapa = train_model.nombrar_clusters(centros_base[perm])

        self.assertEqual(set(mapa.values()), set(config.PERFILES_ORDEN))
        self.assertEqual(mapa[0], "Resistencia Glucémica Temprana")
        self.assertEqual(mapa[1], "Metabolismo Óptimo")
        self.assertEqual(mapa[2], "Seguimiento Prioritario")
        self.assertEqual(mapa[3], "Riesgo Hipertensivo y Sobrepeso")

    def test_presets_mapean_a_los_cuatro_perfiles(self):
        esperados = {
            "Óptimo": "Metabolismo Óptimo",
            "Hipertensivo": "Riesgo Hipertensivo y Sobrepeso",
            "Glucémico": "Resistencia Glucémica Temprana",
            "Prioritario": "Seguimiento Prioritario",
        }
        for preset in config.PRESETS:
            cluster, perfil, distancia, pca_point = web_app.segmentar(preset)
            self.assertEqual(perfil, esperados[preset["etiqueta"]], msg=f"Preset falló: {preset}")
            self.assertIn(cluster, range(4))
            self.assertGreaterEqual(distancia, 0.0)
            self.assertIn("x", pca_point)
            self.assertIn("y", pca_point)


class TestValidacionYComparativa(unittest.TestCase):
    def test_validar_acepta_comas_y_folio_valido(self):
        valores, errores = web_app.validar({
            "folio": "  EXP-101  ",
            "edad": "34",
            "bmi": "27,4",
            "glucosa": "112,5",
            "presion_arterial": "76",
        })
        self.assertEqual(errores, {})
        self.assertEqual(valores["folio"], "EXP-101")
        self.assertEqual(valores["edad"], 34.0)
        self.assertAlmostEqual(valores["bmi"], 27.4)

    def test_validar_rechaza_errores_comunes(self):
        _, errores = web_app.validar({
            "folio": "EXP/INVALIDO<>",
            "edad": "34.5",
            "bmi": "5",
            "glucosa": "",
            "presion_arterial": "nan",
        })
        self.assertIn("folio", errores)
        self.assertIn("edad", errores)
        self.assertIn("bmi", errores)
        self.assertIn("glucosa", errores)
        self.assertIn("presion_arterial", errores)

    def test_comparativa_centroide_tiene_cuatro_variables(self):
        comp = web_app.comparativa_centroide(
            {"edad": 25, "bmi": 22.0, "glucosa": 90.0, "presion_arterial": 65.0},
            "Metabolismo Óptimo",
        )
        self.assertEqual(len(comp), 4)
        self.assertEqual([c["campo"] for c in comp], config.FEATURES)


class TestRutasFlask(unittest.TestCase):
    def setUp(self):
        self.client = web_app.app.test_client()

    def test_pagina_modelo_200(self):
        res = self.client.get("/modelo")
        self.assertEqual(res.status_code, 200)
        html = res.get_data(as_text=True)
        self.assertIn("Davies-Bouldin", html)
        self.assertIn("Calinski-Harabasz", html)
        self.assertIn("Auditoría externa post-hoc", html)

    @patch.object(web_app, "historial")
    def test_index_con_historial(self, mock_hist):
        mock_hist.return_value = {
            "filas": [{
                "id": 7,
                "folio": "PAC-07",
                "edad": 28,
                "bmi": 24.5,
                "glucosa": 95.0,
                "presion_arterial": 68.0,
                "cluster": 0,
                "perfil": "Metabolismo Óptimo",
                "distancia_centroide": 0.65,
                "fecha": datetime(2026, 5, 1, 10, 30),
            }],
            "total": 1,
            "total_filtrado": 1,
            "pagina": 1,
            "total_paginas": 1,
            "limite": 20,
        }
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        html = res.get_data(as_text=True)
        self.assertIn("PAC-07", html)
        self.assertIn("Exportar CSV", html)

    @patch.object(web_app, "historial", side_effect=DatabaseUnavailableError("MySQL apagado"))
    def test_evaluar_invalido_devuelve_400(self, _mock_hist):
        res = self.client.post("/evaluar", data={"edad": "10", "bmi": "", "glucosa": "abc", "presion_arterial": "70"})
        self.assertEqual(res.status_code, 400)
        html = res.get_data(as_text=True)
        self.assertIn("El valor debe estar entre 18 y 90.", html)

    @patch.object(web_app, "guardar", return_value=42)
    def test_evaluar_valido_redirige(self, mock_guardar):
        res = self.client.post("/evaluar", data={
            "folio": "PAC-42",
            "edad": "35",
            "bmi": "39.5",
            "glucosa": "172",
            "presion_arterial": "82",
        })
        self.assertEqual(res.status_code, 302)
        self.assertIn("consulta=42#resultado", res.headers["Location"])
        mock_guardar.assert_called_once()

    @patch.object(web_app, "guardar", side_effect=DatabaseUnavailableError("Sin conexión"))
    def test_evaluar_degrada_sin_mysql(self, _mock_guardar):
        res = self.client.post("/evaluar", data={
            "folio": "TMP-01",
            "edad": "54",
            "bmi": "29.8",
            "glucosa": "138",
            "presion_arterial": "80",
        })
        self.assertEqual(res.status_code, 200)
        html = res.get_data(as_text=True)
        self.assertIn("Resistencia Glucémica Temprana", html)
        self.assertIn("pcaPacienteCanvas", html)
        self.assertIn("Comparativa frente al promedio de su perfil", html)
        self.assertIn("Aviso de base de datos", html)

    @patch.object(web_app, "ensure_db")
    @patch.object(web_app.db, "get_conn")
    def test_exportar_csv(self, mock_conn, _mock_init):
        class FakeCursor:
            def __enter__(self): return self
            def __exit__(self, *a): pass
            def execute(self, sql, params=None): pass
            def fetchall(self):
                return [{
                    "id": 1,
                    "folio": "PAC-01",
                    "fecha": datetime(2026, 5, 1, 9, 0, 0),
                    "edad": 24,
                    "bmi": 22.4,
                    "glucosa": 88.0,
                    "presion_arterial": 64.0,
                    "cluster": 0,
                    "perfil": "Metabolismo Óptimo",
                    "distancia_centroide": 0.4123,
                }]

        class FakeConn:
            def cursor(self): return FakeCursor()
            def close(self): pass

        mock_conn.return_value = FakeConn()
        res = self.client.get("/historial/exportar")
        self.assertEqual(res.status_code, 200)
        self.assertIn("text/csv", res.content_type)
        cuerpo = res.get_data(as_text=True)
        self.assertTrue(cuerpo.startswith("\ufeffID,Folio,Fecha"))
        self.assertIn("PAC-01", cuerpo)
        self.assertIn("Metabolismo Óptimo", cuerpo)


if __name__ == "__main__":
    unittest.main()
