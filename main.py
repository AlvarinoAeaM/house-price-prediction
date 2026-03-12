"""
main.py — Punto de entrada del proyecto de predicción de precios de viviendas.

Flujo completo:
    1. Genera (o reutiliza) el dataset 'data/housing.csv'.
    2. Limpia y prepara los datos.
    3. Entrena el modelo de regresión lineal.
    4. Muestra métricas de evaluación.
    5. Muestra los coeficientes del modelo.
    6. Genera gráficos de análisis.
    7. Guarda el modelo entrenado en 'model/modelo_viviendas.pkl'.
"""

import os
import sys

# Asegurar que el directorio de trabajo sea la raíz del proyecto
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# Añadir el directorio raíz al path de Python para importaciones relativas
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model.train_model import (
    cargar_y_limpiar_datos,
    construir_pipeline,
    entrenar_y_evaluar,
    obtener_coeficientes,
    generar_graficos,
    guardar_modelo,
)


def main():
    print("=" * 60)
    print("  PROYECTO: PREDICCIÓN DE PRECIOS DE VIVIENDAS")
    print("  Modelo: Regresión Lineal | scikit-learn")
    print("=" * 60 + "\n")

    # ── PASO 1: Generar datos si no existen ──────────────────────
    ruta_csv = "data/housing.csv"
    if not os.path.exists(ruta_csv):
        print("[PASO 1] Generando dataset sintético...\n")
        exec(open("data/generate_data.py").read())
    else:
        print(f"[PASO 1] Dataset encontrado en '{ruta_csv}'. Reutilizando.\n")

    # ── PASO 2: Cargar y limpiar datos ───────────────────────────
    print("[PASO 2] Cargando y limpiando datos...\n")
    df = cargar_y_limpiar_datos(ruta_csv)

    # ── PASO 3: Construir pipeline ───────────────────────────────
    print("[PASO 3] Construyendo pipeline de preprocesamiento + modelo...\n")
    pipeline = construir_pipeline()

    # ── PASO 4: Entrenar y evaluar ───────────────────────────────
    print("[PASO 4] Entrenando y evaluando el modelo...\n")
    pipeline_entrenado, metricas, X_test, y_test, y_pred = entrenar_y_evaluar(df, pipeline)

    print("\n[RESULTADO] Métricas de evaluación en el conjunto de prueba:")
    print(f"  ✔ RMSE  (Error cuadrático medio raíz) : {metricas['RMSE']:,.2f} €")
    print(f"  ✔ MAE   (Error absoluto medio)        : {metricas['MAE']:,.2f} €")
    print(f"  ✔ R²    (Coeficiente de determinación): {metricas['R2']:.4f}")

    # ── PASO 5: Coeficientes del modelo ──────────────────────────
    print("\n[PASO 5] Coeficientes del modelo (ordenados por importancia):")
    df_coef = obtener_coeficientes(pipeline_entrenado, df)
    print(df_coef.to_string(index=False))

    # ── PASO 6: Generar gráficos ─────────────────────────────────
    print("\n[PASO 6] Generando gráficos de análisis...")
    generar_graficos(df, y_test, y_pred, carpeta_salida="graficos")

    # ── PASO 7: Guardar el modelo ────────────────────────────────
    print("\n[PASO 7] Guardando el modelo entrenado...")
    os.makedirs("model", exist_ok=True)
    guardar_modelo(pipeline_entrenado, ruta="model/modelo_viviendas.pkl")

    print("\n" + "=" * 60)
    print("  Pipeline completado con éxito.")
    print("  Ejecuta 'streamlit run app.py' para la interfaz web.")
    print("=" * 60)


if __name__ == "__main__":
    main()
