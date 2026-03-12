"""
Script para generar un dataset sintético realista de precios de viviendas.
Este script crea datos con correlaciones realistas entre las características.
"""

import numpy as np
import pandas as pd

# Semilla para reproducibilidad
np.random.seed(42)

n_samples = 1000

# Ubicaciones con factores de precio asociados
ubicaciones = {
    "Centro": 1.5,
    "Norte": 1.2,
    "Sur": 0.9,
    "Este": 1.0,
    "Oeste": 1.1,
    "Periferia": 0.7
}

ubicacion_lista = np.random.choice(list(ubicaciones.keys()), size=n_samples)

# Número de habitaciones: entre 1 y 6
habitaciones = np.random.randint(1, 7, size=n_samples)

# Número de baños: correlacionado con habitaciones
banos = np.clip(
    np.round(habitaciones * 0.6 + np.random.normal(0, 0.5, size=n_samples)).astype(int),
    1, 4
)

# Tamaño en m²: correlacionado con habitaciones
tamano_m2 = np.clip(
    habitaciones * 20 + np.random.normal(30, 15, size=n_samples),
    30, 350
).round(1)

# Antigüedad en años: entre 0 y 50
antiguedad = np.random.randint(0, 51, size=n_samples)

# Precio base (en euros)
precio_base = (
    tamano_m2 * 1500                            # precio por m²
    + habitaciones * 8000                        # valor por habitación
    + banos * 5000                               # valor por baño
    - antiguedad * 1200                          # depreciación por año
    + np.array([ubicaciones[u] for u in ubicacion_lista]) * 40000  # factor de ubicación
    + np.random.normal(0, 15000, size=n_samples) # ruido aleatorio
)

# Asegurar que todos los precios sean positivos y realistas
precio = np.clip(precio_base, 50000, 900000).round(-2)

# Crear el DataFrame
df = pd.DataFrame({
    "tamano_m2": tamano_m2,
    "habitaciones": habitaciones,
    "banos": banos,
    "ubicacion": ubicacion_lista,
    "antiguedad": antiguedad,
    "precio": precio.astype(int)
})

# Introducir algunos valores faltantes (~3%) para ejercitar la limpieza
mask_tamano = np.random.random(n_samples) < 0.03
mask_precio = np.random.random(n_samples) < 0.02
df.loc[mask_tamano, "tamano_m2"] = np.nan
df.loc[mask_precio, "precio"] = np.nan

# Guardar el CSV
df.to_csv("data/housing.csv", index=False)
print(f"Dataset generado: {len(df)} filas, {df.shape[1]} columnas")
print(df.describe())
