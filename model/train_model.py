"""
Módulo de entrenamiento del modelo de predicción de precios de viviendas.
Incluye: carga de datos, limpieza, preparación de características,
entrenamiento con regresión lineal y evaluación del modelo.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Backend sin interfaz gráfica para entornos de servidor
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
import os


# ─────────────────────────────────────────────
# 1. CARGA Y LIMPIEZA DE DATOS
# ─────────────────────────────────────────────

def cargar_y_limpiar_datos(ruta_csv: str) -> pd.DataFrame:
    """
    Carga el dataset desde un CSV y aplica limpieza básica:
        - Elimina filas con valores nulos en columnas críticas.
        - Elimina outliers usando el rango intercuartílico (IQR) en 'precio'.
        - Reinicia el índice del DataFrame resultante.
    """
    df = pd.read_csv(ruta_csv)
    print(f"[INFO] Dataset cargado: {df.shape[0]} filas, {df.shape[1]} columnas")
    print(f"[INFO] Valores nulos por columna:\n{df.isnull().sum()}\n")

    # Eliminar filas con nulos en cualquier columna
    df = df.dropna()
    print(f"[INFO] Filas tras eliminar nulos: {df.shape[0]}")

    # Eliminar outliers en 'precio' usando el método IQR
    Q1 = df["precio"].quantile(0.25)
    Q3 = df["precio"].quantile(0.75)
    IQR = Q3 - Q1
    limite_inferior = Q1 - 1.5 * IQR
    limite_superior = Q3 + 1.5 * IQR
    antes = len(df)
    df = df[(df["precio"] >= limite_inferior) & (df["precio"] <= limite_superior)]
    print(f"[INFO] Outliers eliminados en 'precio': {antes - len(df)} filas")
    print(f"[INFO] Filas finales tras limpieza: {df.shape[0]}\n")

    return df.reset_index(drop=True)


# ─────────────────────────────────────────────
# 2. CONSTRUCCIÓN DEL PIPELINE DE ML
# ─────────────────────────────────────────────

def construir_pipeline() -> Pipeline:
    """
    Construye un pipeline de scikit-learn que:
        - Escala las variables numéricas con StandardScaler.
        - Codifica la variable categórica 'ubicacion' con OneHotEncoder.
        - Entrena un modelo de Regresión Lineal.
    """
    # Columnas numéricas y categóricas
    columnas_numericas = ["tamano_m2", "habitaciones", "banos", "antiguedad"]
    columnas_categoricas = ["ubicacion"]

    # Transformador: escala numéricas y codifica categóricas
    preprocesador = ColumnTransformer(transformers=[
        ("num", StandardScaler(), columnas_numericas),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), columnas_categoricas),
    ])

    # Pipeline completo: preprocesamiento + regresión lineal
    pipeline = Pipeline(steps=[
        ("preprocesador", preprocesador),
        ("modelo", LinearRegression()),
    ])

    return pipeline


# ─────────────────────────────────────────────
# 3. ENTRENAMIENTO Y EVALUACIÓN
# ─────────────────────────────────────────────

def entrenar_y_evaluar(df: pd.DataFrame, pipeline: Pipeline):
    """
    Divide los datos en entrenamiento (80%) y prueba (20%),
    entrena el pipeline y calcula métricas de evaluación.
    Devuelve el pipeline entrenado y un diccionario con las métricas.
    """
    # Separar características (X) y variable objetivo (y)
    X = df[["tamano_m2", "habitaciones", "banos", "ubicacion", "antiguedad"]]
    y = df["precio"]

    # División estratificada temporal no es necesaria en regresión; usamos shuffle=True
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"[INFO] Tamaño entrenamiento: {X_train.shape[0]} | Prueba: {X_test.shape[0]}")

    # Entrenamiento
    pipeline.fit(X_train, y_train)
    print("[INFO] Modelo entrenado correctamente.\n")

    # Predicciones sobre el conjunto de prueba
    y_pred = pipeline.predict(X_test)

    # Métricas
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae  = mean_absolute_error(y_test, y_pred)
    r2   = r2_score(y_test, y_pred)

    metricas = {"RMSE": rmse, "MAE": mae, "R2": r2}
    print("─" * 40)
    print(f"  RMSE  : {rmse:,.2f} €")
    print(f"  MAE   : {mae:,.2f} €")
    print(f"  R²    : {r2:.4f}")
    print("─" * 40)

    return pipeline, metricas, X_test, y_test, y_pred


# ─────────────────────────────────────────────
# 4. COEFICIENTES DEL MODELO
# ─────────────────────────────────────────────

def obtener_coeficientes(pipeline: Pipeline, df: pd.DataFrame) -> pd.DataFrame:
    """
    Extrae los coeficientes del modelo lineal junto con los nombres
    de las características (incluidas las columnas dummy generadas
    por OneHotEncoder).
    """
    preprocesador = pipeline.named_steps["preprocesador"]
    modelo = pipeline.named_steps["modelo"]

    # Nombres de columnas numéricas
    nombres_num = ["tamano_m2", "habitaciones", "banos", "antiguedad"]

    # Nombres de columnas generadas por OneHotEncoder
    enc = preprocesador.named_transformers_["cat"]
    nombres_cat = list(enc.get_feature_names_out(["ubicacion"]))

    nombres_features = nombres_num + nombres_cat
    coeficientes = modelo.coef_

    df_coef = pd.DataFrame({
        "Característica": nombres_features,
        "Coeficiente": coeficientes
    }).sort_values("Coeficiente", ascending=False)

    return df_coef


# ─────────────────────────────────────────────
# 5. VISUALIZACIONES
# ─────────────────────────────────────────────

def generar_graficos(df: pd.DataFrame, y_test, y_pred, carpeta_salida: str = "graficos"):
    """
    Genera y guarda cuatro gráficos de análisis:
        1. Distribución de precios.
        2. Scatter: tamaño vs precio.
        3. Heatmap de correlación.
        4. Predicho vs Real.
    """
    os.makedirs(carpeta_salida, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="muted")

    # --- Gráfico 1: Distribución de precios ---
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(df["precio"], bins=40, kde=True, color="steelblue", ax=ax)
    ax.set_title("Distribución de Precios de Viviendas", fontsize=14)
    ax.set_xlabel("Precio (€)")
    ax.set_ylabel("Frecuencia")
    plt.tight_layout()
    fig.savefig(os.path.join(carpeta_salida, "distribucion_precios.png"), dpi=120)
    plt.close(fig)

    # --- Gráfico 2: Tamaño vs Precio (scatter) ---
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.scatterplot(data=df, x="tamano_m2", y="precio",
                    hue="ubicacion", alpha=0.6, ax=ax)
    ax.set_title("Tamaño (m²) vs Precio por Ubicación", fontsize=14)
    ax.set_xlabel("Tamaño (m²)")
    ax.set_ylabel("Precio (€)")
    plt.tight_layout()
    fig.savefig(os.path.join(carpeta_salida, "tamano_vs_precio.png"), dpi=120)
    plt.close(fig)

    # --- Gráfico 3: Heatmap de correlación ---
    fig, ax = plt.subplots(figsize=(7, 5))
    columnas_num = ["tamano_m2", "habitaciones", "banos", "antiguedad", "precio"]
    correlacion = df[columnas_num].corr()
    sns.heatmap(correlacion, annot=True, fmt=".2f", cmap="coolwarm",
                linewidths=0.5, ax=ax)
    ax.set_title("Heatmap de Correlación entre Variables", fontsize=14)
    plt.tight_layout()
    fig.savefig(os.path.join(carpeta_salida, "heatmap_correlacion.png"), dpi=120)
    plt.close(fig)

    # --- Gráfico 4: Predicho vs Real ---
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(y_test, y_pred, alpha=0.5, color="darkorange", edgecolors="white", s=60)
    lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    ax.plot(lims, lims, "k--", lw=1.5, label="Predicción perfecta")
    ax.set_title("Predicho vs Real", fontsize=14)
    ax.set_xlabel("Precio Real (€)")
    ax.set_ylabel("Precio Predicho (€)")
    ax.legend()
    plt.tight_layout()
    fig.savefig(os.path.join(carpeta_salida, "predicho_vs_real.png"), dpi=120)
    plt.close(fig)

    print(f"[INFO] Gráficos guardados en '{carpeta_salida}/'")


# ─────────────────────────────────────────────
# 6. GUARDAR MODELO
# ─────────────────────────────────────────────

def guardar_modelo(pipeline: Pipeline, ruta: str = "model/modelo_viviendas.pkl"):
    """Serializa el pipeline completo con joblib para su reutilización."""
    joblib.dump(pipeline, ruta)
    print(f"[INFO] Modelo guardado en '{ruta}'")


def cargar_modelo(ruta: str = "model/modelo_viviendas.pkl") -> Pipeline:
    """Carga un pipeline previamente serializado con joblib."""
    return joblib.load(ruta)


# ─────────────────────────────────────────────
# 7. EJECUCIÓN COMO SCRIPT INDEPENDIENTE
# ─────────────────────────────────────────────

if __name__ == "__main__":
    # Cambiar al directorio raíz del proyecto
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    # Generar datos si no existen
    if not os.path.exists("data/housing.csv"):
        print("[INFO] Generando dataset sintético...")
        exec(open("data/generate_data.py").read())

    # Paso 1: Cargar y limpiar datos
    df = cargar_y_limpiar_datos("data/housing.csv")

    # Paso 2: Construir pipeline
    pipeline = construir_pipeline()

    # Paso 3: Entrenar y evaluar
    pipeline_entrenado, metricas, X_test, y_test, y_pred = entrenar_y_evaluar(df, pipeline)

    # Paso 4: Mostrar coeficientes
    print("\n[INFO] Coeficientes del modelo:")
    print(obtener_coeficientes(pipeline_entrenado, df).to_string(index=False))

    # Paso 5: Guardar gráficos
    generar_graficos(df, y_test, y_pred)

    # Paso 6: Guardar modelo entrenado
    guardar_modelo(pipeline_entrenado)
