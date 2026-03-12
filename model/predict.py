"""
Módulo de predicción de precios de viviendas.
Expone la función `predecir_precio` para usar el modelo entrenado.
"""

import os
import joblib
import pandas as pd
import numpy as np
from typing import Optional


def predecir_precio(
    tamano_m2: float,
    habitaciones: int,
    banos: int,
    ubicacion: str,
    antiguedad: int,
    ruta_modelo: str = "model/modelo_viviendas.pkl"
) -> float:
    """
    Predice el precio de una vivienda dado el conjunto de características.

    Parámetros
    ----------
    tamano_m2    : Superficie de la vivienda en metros cuadrados.
    habitaciones : Número de habitaciones.
    banos        : Número de baños.
    ubicacion    : Zona de la ciudad ('Centro', 'Norte', 'Sur', 'Este', 'Oeste', 'Periferia').
    antiguedad   : Años desde la construcción (0 = nuevo).
    ruta_modelo  : Ruta al archivo .pkl del pipeline entrenado.

    Retorna
    -------
    float : Precio estimado en euros.
    """
    # Verificar que el modelo existe
    if not os.path.exists(ruta_modelo):
        raise FileNotFoundError(
            f"Modelo no encontrado en '{ruta_modelo}'. "
            "Ejecuta primero 'model/train_model.py'."
        )

    # Cargar el pipeline completo (preprocesador + modelo)
    pipeline = joblib.load(ruta_modelo)

    # Crear DataFrame con una sola fila (formato esperado por el pipeline)
    entrada = pd.DataFrame([{
        "tamano_m2": float(tamano_m2),
        "habitaciones": int(habitaciones),
        "banos": int(banos),
        "ubicacion": ubicacion,
        "antiguedad": int(antiguedad),
    }])

    # Realizar la predicción
    precio_predicho = pipeline.predict(entrada)[0]

    # Asegurarse de que el precio sea positivo
    return max(float(precio_predicho), 0.0)


def predecir_precio_con_intervalo(
    tamano_m2: float,
    habitaciones: int,
    banos: int,
    ubicacion: str,
    antiguedad: int,
    margen_error: float = 0.12,
    ruta_modelo: str = "model/modelo_viviendas.pkl"
) -> dict:
    """
    Predice el precio con un intervalo de confianza aproximado.

    Parámetros adicionales
    ----------------------
    margen_error : Margen relativo para el intervalo (12% por defecto,
                    calibrado según el RMSE observado).

    Retorna
    -------
    dict con 'precio', 'precio_min' y 'precio_max'.
    """
    precio = predecir_precio(
        tamano_m2, habitaciones, banos, ubicacion, antiguedad, ruta_modelo
    )
    return {
        "precio": round(precio, -2),
        "precio_min": round(precio * (1 - margen_error), -2),
        "precio_max": round(precio * (1 + margen_error), -2),
    }


# ─────────────────────────────────────────────
# Ejecución interactiva (CLI)
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    print("=" * 50)
    print("  PREDICCIÓN DE PRECIO DE VIVIENDA")
    print("=" * 50)

    try:
        tamano = float(input("Tamaño en m²: "))
        habitaciones = int(input("Número de habitaciones: "))
        banos = int(input("Número de baños: "))
        ubicacion = input("Ubicación (Centro/Norte/Sur/Este/Oeste/Periferia): ")
        antiguedad = int(input("Antigüedad en años: "))

        resultado = predecir_precio_con_intervalo(
            tamano, habitaciones, banos, ubicacion, antiguedad
        )

        print("\n" + "─" * 40)
        print(f"  Precio estimado  : {resultado['precio']:,.0f} €")
        print(f"  Rango mínimo     : {resultado['precio_min']:,.0f} €")
        print(f"  Rango máximo     : {resultado['precio_max']:,.0f} €")
        print("─" * 40)

    except FileNotFoundError as e:
        print(f"[ERROR] {e}")
        sys.exit(1)
    except ValueError:
        print("[ERROR] Por favor, introduce valores numéricos válidos.")
        sys.exit(1)
