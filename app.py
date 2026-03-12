"""
app.py — Interfaz web con Streamlit para predicción de precios de viviendas.

Funcionalidades:
    - Análisis exploratorio del dataset (EDA).
    - Visualizaciones interactivas.
    - Formulario para predecir el precio de una vivienda.
    - Entrenamiento automático del modelo si no existe.
"""

import os
import sys
import warnings
warnings.filterwarnings("ignore")

# Asegurar que el directorio de trabajo sea la raíz del proyecto
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from model.train_model import (
    cargar_y_limpiar_datos,
    construir_pipeline,
    entrenar_y_evaluar,
    obtener_coeficientes,
    guardar_modelo,
)
from model.predict import predecir_precio_con_intervalo

# ─────────────────────────────────────────────
# Configuración de la página
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Predicción de Precios de Viviendas",
    page_icon="🏠",
    layout="wide",
)


# ─────────────────────────────────────────────
# Funciones auxiliares con caché
# ─────────────────────────────────────────────

@st.cache_data
def cargar_datos():
    """Genera el dataset (si no existe) y lo carga limpio."""
    ruta = "data/housing.csv"
    if not os.path.exists(ruta):
        exec(open("data/generate_data.py").read(), {"__file__": "data/generate_data.py"})
    return cargar_y_limpiar_datos(ruta)


@st.cache_resource
def obtener_modelo(df):
    """
    Devuelve el pipeline entrenado.
    Lo entrena y guarda si el archivo .pkl no existe.
    """
    ruta_pkl = "model/modelo_viviendas.pkl"
    if not os.path.exists(ruta_pkl):
        os.makedirs("model", exist_ok=True)
        pipeline = construir_pipeline()
        pipeline_entrenado, metricas, X_test, y_test, y_pred = entrenar_y_evaluar(df, pipeline)
        guardar_modelo(pipeline_entrenado, ruta_pkl)
        return pipeline_entrenado, metricas, y_test, y_pred
    else:
        import joblib
        pipeline_entrenado = joblib.load(ruta_pkl)
        # Re-calcular métricas para mostrarlas en la app
        pipeline_tmp = construir_pipeline()
        _, metricas, _, y_test, y_pred = entrenar_y_evaluar(df, pipeline_tmp)
        return pipeline_entrenado, metricas, y_test, y_pred


# ─────────────────────────────────────────────
# Sidebar de navegación
# ─────────────────────────────────────────────

st.sidebar.title("🏠 Menú de Navegación")
seccion = st.sidebar.radio(
    "Selecciona una sección:",
    ["📊 Análisis Exploratorio", "📈 Visualizaciones", "🤖 Modelo y Métricas", "🔮 Predicción de Precio"]
)

# ─────────────────────────────────────────────
# Carga de datos y modelo (con spinner)
# ─────────────────────────────────────────────

with st.spinner("Cargando datos y modelo..."):
    df = cargar_datos()
    pipeline, metricas, y_test, y_pred = obtener_modelo(df)


# ─────────────────────────────────────────────
# SECCIÓN 1: Análisis Exploratorio
# ─────────────────────────────────────────────

if seccion == "📊 Análisis Exploratorio":
    st.title("📊 Análisis Exploratorio del Dataset")
    st.markdown("Dataset de viviendas con **{} registros** tras la limpieza.".format(len(df)))

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total de viviendas", f"{len(df):,}")
    col2.metric("Precio medio", f"{df['precio'].mean():,.0f} €")
    col3.metric("Precio mínimo", f"{df['precio'].min():,.0f} €")
    col4.metric("Precio máximo", f"{df['precio'].max():,.0f} €")

    st.divider()

    st.subheader("Vista previa del dataset")
    st.dataframe(df.head(20), use_container_width=True)

    st.subheader("Estadísticas descriptivas")
    st.dataframe(df.describe().round(2), use_container_width=True)

    st.subheader("Distribución por Ubicación")
    dist_ubicacion = df["ubicacion"].value_counts().reset_index()
    dist_ubicacion.columns = ["Ubicación", "Cantidad"]
    st.bar_chart(dist_ubicacion.set_index("Ubicación"))

    st.subheader("Precio medio por Ubicación")
    precio_ubi = df.groupby("ubicacion")["precio"].mean().sort_values(ascending=False).reset_index()
    precio_ubi.columns = ["Ubicación", "Precio medio (€)"]
    precio_ubi["Precio medio (€)"] = precio_ubi["Precio medio (€)"].round(0)
    st.dataframe(precio_ubi, use_container_width=True)


# ─────────────────────────────────────────────
# SECCIÓN 2: Visualizaciones
# ─────────────────────────────────────────────

elif seccion == "📈 Visualizaciones":
    st.title("📈 Visualizaciones del Dataset")
    sns.set_theme(style="whitegrid", palette="muted")

    # Distribución de precios
    st.subheader("Distribución de Precios")
    fig, ax = plt.subplots(figsize=(9, 4))
    sns.histplot(df["precio"], bins=40, kde=True, color="steelblue", ax=ax)
    ax.set_xlabel("Precio (€)")
    ax.set_ylabel("Frecuencia")
    ax.set_title("Distribución de Precios de Viviendas")
    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    # Scatter: Tamaño vs Precio
    st.subheader("Tamaño (m²) vs Precio por Ubicación")
    fig2, ax2 = plt.subplots(figsize=(9, 5))
    sns.scatterplot(data=df, x="tamano_m2", y="precio",
                    hue="ubicacion", alpha=0.6, ax=ax2)
    ax2.set_xlabel("Tamaño (m²)")
    ax2.set_ylabel("Precio (€)")
    st.pyplot(fig2)
    plt.close(fig2)

    st.divider()

    # Heatmap de correlación
    st.subheader("Heatmap de Correlación")
    cols_num = ["tamano_m2", "habitaciones", "banos", "antiguedad", "precio"]
    fig3, ax3 = plt.subplots(figsize=(7, 5))
    sns.heatmap(df[cols_num].corr(), annot=True, fmt=".2f",
                cmap="coolwarm", linewidths=0.5, ax=ax3)
    ax3.set_title("Correlación entre Variables")
    st.pyplot(fig3)
    plt.close(fig3)

    st.divider()

    # Boxplot precio por ubicación
    st.subheader("Distribución de Precio por Ubicación")
    fig4, ax4 = plt.subplots(figsize=(9, 5))
    order = df.groupby("ubicacion")["precio"].median().sort_values(ascending=False).index
    sns.boxplot(data=df, x="ubicacion", y="precio", order=order,
                palette="pastel", ax=ax4)
    ax4.set_xlabel("Ubicación")
    ax4.set_ylabel("Precio (€)")
    st.pyplot(fig4)
    plt.close(fig4)


# ─────────────────────────────────────────────
# SECCIÓN 3: Modelo y Métricas
# ─────────────────────────────────────────────

elif seccion == "🤖 Modelo y Métricas":
    st.title("🤖 Modelo de Machine Learning")

    st.subheader("Descripción del Modelo")
    st.markdown("""
    **Tipo de modelo:** Regresión Lineal (`LinearRegression` de scikit-learn)

    **Pipeline de procesamiento:**
    1. `StandardScaler` → Normaliza las variables numéricas (media=0, std=1).
    2. `OneHotEncoder` → Convierte la variable categórica *ubicación* en variables dummy.
    3. `LinearRegression` → Modelo de regresión lineal múltiple.

    **División de datos:**
    - 80% para entrenamiento
    - 20% para evaluación
    """)

    st.divider()
    st.subheader("Métricas de Evaluación (conjunto de prueba)")

    col1, col2, col3 = st.columns(3)
    col1.metric("RMSE", f"{metricas['RMSE']:,.0f} €",
                help="Error cuadrático medio raíz — penaliza más los errores grandes.")
    col2.metric("MAE", f"{metricas['MAE']:,.0f} €",
                help="Error absoluto medio — error promedio en euros.")
    col3.metric("R²", f"{metricas['R2']:.4f}",
                help="Coeficiente de determinación — 1.0 es perfecto.")

    st.divider()
    st.subheader("Predicho vs Real")
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(y_test, y_pred, alpha=0.5, color="darkorange", edgecolors="white", s=60)
    lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    ax.plot(lims, lims, "k--", lw=1.5, label="Predicción perfecta")
    ax.set_xlabel("Precio Real (€)")
    ax.set_ylabel("Precio Predicho (€)")
    ax.set_title("Predicho vs Real")
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)

    st.divider()
    st.subheader("Coeficientes del Modelo")
    df_coef = obtener_coeficientes(pipeline, df)
    st.dataframe(df_coef, use_container_width=True)

    fig_coef, ax_coef = plt.subplots(figsize=(9, 5))
    colors = ["#2ecc71" if c > 0 else "#e74c3c" for c in df_coef["Coeficiente"]]
    ax_coef.barh(df_coef["Característica"], df_coef["Coeficiente"], color=colors)
    ax_coef.axvline(0, color="black", linewidth=0.8)
    ax_coef.set_xlabel("Coeficiente (€ por unidad de la variable escalada)")
    ax_coef.set_title("Importancia de cada Característica")
    plt.tight_layout()
    st.pyplot(fig_coef)
    plt.close(fig_coef)


# ─────────────────────────────────────────────
# SECCIÓN 4: Predicción de Precio
# ─────────────────────────────────────────────

elif seccion == "🔮 Predicción de Precio":
    st.title("🔮 Estima el Precio de tu Vivienda")
    st.markdown("Introduce las características de la vivienda y el modelo calculará un precio estimado.")

    with st.form("formulario_prediccion"):
        col1, col2 = st.columns(2)

        with col1:
            tamano = st.slider("Tamaño (m²)", min_value=30, max_value=350,
                                value=100, step=5, help="Superficie total en metros cuadrados.")
            habitaciones = st.selectbox("Número de habitaciones",
                                        options=[1, 2, 3, 4, 5, 6], index=2)
            banos = st.selectbox("Número de baños",
                                    options=[1, 2, 3, 4], index=1)

        with col2:
            ubicacion = st.selectbox(
                "Ubicación",
                options=["Centro", "Norte", "Sur", "Este", "Oeste", "Periferia"],
                index=0,
                help="Zona de la ciudad donde se encuentra la vivienda."
            )
            antiguedad = st.slider(
                "Antigüedad (años)", min_value=0, max_value=50,
                value=10, step=1, help="Años desde la construcción (0 = nueva construcción)."
            )

        submitted = st.form_submit_button("🔍 Calcular precio estimado", use_container_width=True)

    if submitted:
        with st.spinner("Calculando precio..."):
            try:
                resultado = predecir_precio_con_intervalo(
                    tamano_m2=tamano,
                    habitaciones=habitaciones,
                    banos=banos,
                    ubicacion=ubicacion,
                    antiguedad=antiguedad,
                )

                st.success("Precio estimado calculado correctamente.")

                col_r1, col_r2, col_r3 = st.columns(3)
                col_r1.metric("💰 Precio estimado",
                                f"{resultado['precio']:,.0f} €")
                col_r2.metric("📉 Rango mínimo",
                                f"{resultado['precio_min']:,.0f} €")
                col_r3.metric("📈 Rango máximo",
                                f"{resultado['precio_max']:,.0f} €")

                st.info(
                    f"El modelo estima un precio de **{resultado['precio']:,.0f} €** "
                    f"con un margen de ±12% (entre {resultado['precio_min']:,.0f} € "
                    f"y {resultado['precio_max']:,.0f} €) para una vivienda de "
                    f"**{tamano} m²** con **{habitaciones} habitaciones**, "
                    f"**{banos} baños**, en la zona **{ubicacion}** "
                    f"y **{antiguedad} años** de antigüedad."
                )

                # Mini tabla de resumen
                st.subheader("Resumen de la vivienda analizada")
                resumen = pd.DataFrame([{
                    "Tamaño (m²)": tamano,
                    "Habitaciones": habitaciones,
                    "Baños": banos,
                    "Ubicación": ubicacion,
                    "Antigüedad (años)": antiguedad,
                    "Precio estimado (€)": f"{resultado['precio']:,.0f}",
                }])
                st.dataframe(resumen, use_container_width=True, hide_index=True)

            except FileNotFoundError as e:
                st.error(str(e))
            except Exception as e:
                st.error(f"Error al realizar la predicción: {e}")

    # Información extra sobre el modelo
    with st.expander("ℹ️ ¿Cómo funciona el modelo?"):
        st.markdown("""
        El modelo utiliza **Regresión Lineal Múltiple** entrenada con un dataset sintético
        de 1.000 viviendas. El pipeline incluye:

        1. **StandardScaler** — normaliza las variables numéricas para que el modelo
            trate a todas las características de forma equitativa.
        2. **OneHotEncoder** — convierte la variable categórica *ubicación* en columnas
            binarias (una por cada zona).
        3. **LinearRegression** — aprende los coeficientes que mejor explican el precio
            como combinación lineal de las características.

        El intervalo de confianza (±12%) está calibrado aproximadamente según el RMSE
        observado durante la evaluación del modelo.
        """)

# ─────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────
st.sidebar.divider()
st.sidebar.caption("Proyecto de ML — Predicción de Precios de Viviendas")
st.sidebar.caption("Stack: Python · scikit-learn · pandas · Streamlit")
