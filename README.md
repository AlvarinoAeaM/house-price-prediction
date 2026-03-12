# 🏠 House Price Prediction - ML Project

![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)

Un proyecto completo de Machine Learning para predecir precios de viviendas usando Regresión Lineal. Incluye análisis exploratorio de datos (EDA), pipeline de preprocesamiento, entrenamiento del modelo, evaluación de métricas y una aplicación web interactiva con Streamlit.

## 📊 Demo de la Aplicación

> **Nota:** Agrega aquí screenshots de tu app Streamlit corriendo

La aplicación permite:
- Explorar el dataset con estadísticas descriptivas
- Visualizar correlaciones y distribuciones
- Analizar el rendimiento del modelo
- **Predecir precios de viviendas** ingresando características

---

## ✨ Características del Proyecto

### 🔬 Machine Learning Pipeline Completo

```
Pipeline End-to-End
├── 📊 Generación de datos sintéticos realistas
├── 🧹 Limpieza de datos (nulos + outliers IQR)
├── 🔧 Preprocesamiento
│   ├── StandardScaler (normalización)
│   └── OneHotEncoder (encoding categórico)
├── 🤖 Modelo de Regresión Lineal
├── 📈 Evaluación con múltiples métricas
├── 📊 Visualizaciones profesionales
└── 💾 Serialización del modelo (joblib)
```

### 📈 Análisis Exploratorio de Datos (EDA)

- Estadísticas descriptivas completas
- Identificación y eliminación de outliers con método IQR
- Análisis de correlaciones entre variables
- Visualizaciones de distribuciones
- Segmentación por ubicación geográfica

### 🎯 Características del Dataset

| Variable | Descripción | Tipo |
|----------|-------------|------|
| **tamano_m2** | Superficie de la vivienda en m² | Numérica |
| **habitaciones** | Número de habitaciones (1-6) | Numérica |
| **banos** | Número de baños (1-4) | Numérica |
| **ubicacion** | Zona de la ciudad | Categórica |
| **antiguedad** | Años desde construcción | Numérica |
| **precio** | Precio en euros (variable objetivo) | Numérica |

**Ubicaciones:** Centro, Norte, Sur, Este, Oeste, Periferia

---

## 🛠️ Stack Tecnológico

### Librerías de Data Science

```python
pandas >= 2.0.0          # Manipulación y análisis de datos
numpy >= 1.24.0          # Operaciones numéricas
scikit-learn >= 1.3.0    # Machine Learning
```

### Visualización

```python
matplotlib >= 3.7.0      # Gráficos estáticos
seaborn >= 0.12.0        # Visualizaciones estadísticas
```

### Aplicación Web

```python
streamlit >= 1.28.0      # Framework web interactivo
```

### Persistencia

```python
joblib >= 1.3.0          # Serialización del modelo
```

---

## 🚀 Instalación y Uso

### Prerrequisitos

- Python 3.8 o superior
- pip (gestor de paquetes)

### Instalación

1. **Clonar el repositorio**
```bash
git clone https://github.com/AlvarinoAeaM/house-price-prediction.git
cd house-price-prediction
```

2. **Crear entorno virtual** (recomendado)
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Mac/Linux
python3 -m venv venv
source venv/bin/activate
```

3. **Instalar dependencias**
```bash
pip install -r requirements.txt
```

---

## 📖 Guía de Uso

### Opción 1: Pipeline Completo (Entrenamiento)

Ejecuta el pipeline completo desde cero:

```bash
python main.py
```

**Este script:**
1. ✅ Genera el dataset sintético (si no existe)
2. ✅ Limpia los datos (nulos + outliers)
3. ✅ Construye el pipeline de ML
4. ✅ Entrena el modelo de Regresión Lineal
5. ✅ Evalúa el modelo con métricas (RMSE, MAE, R²)
6. ✅ Muestra los coeficientes del modelo
7. ✅ Genera 4 gráficos de análisis
8. ✅ Guarda el modelo entrenado en `model/modelo_viviendas.pkl`

**Salida esperada:**
```
====================================================
  PROYECTO: PREDICCIÓN DE PRECIOS DE VIVIENDAS
  Modelo: Regresión Lineal | scikit-learn
====================================================

[PASO 1] Dataset encontrado en 'data/housing.csv'. Reutilizando.
[PASO 2] Cargando y limpiando datos...
[INFO] Dataset cargado: 1000 filas, 6 columnas
[INFO] Filas tras eliminar nulos: 950
[INFO] Outliers eliminados en 'precio': 45 filas
[INFO] Filas finales tras limpieza: 905

[PASO 4] Entrenando y evaluando el modelo...
[INFO] Tamaño entrenamiento: 724 | Prueba: 181

[RESULTADO] Métricas de evaluación en el conjunto de prueba:
  ✔ RMSE  (Error cuadrático medio raíz) : 24,315.00 €
  ✔ MAE   (Error absoluto medio)        : 18,450.00 €
  ✔ R²    (Coeficiente de determinación): 0.9523

[PASO 6] Generando gráficos de análisis...
[INFO] Gráficos guardados en 'graficos/'

[PASO 7] Guardando el modelo entrenado...
[INFO] Modelo guardado en 'model/modelo_viviendas.pkl'
```

---

### Opción 2: Aplicación Web Interactiva

Lanza la aplicación web con Streamlit:

```bash
streamlit run app.py
```

La aplicación se abrirá en `http://localhost:8501`

**Funcionalidades de la App:**

#### 📊 Sección 1: Análisis Exploratorio
- Vista previa del dataset
- Estadísticas descriptivas
- Distribución por ubicación
- Precio medio por zona

#### 📈 Sección 2: Visualizaciones
- Distribución de precios (histograma + KDE)
- Scatter plot: Tamaño vs Precio por ubicación
- Heatmap de correlación entre variables
- Boxplot de precio por ubicación

#### 🤖 Sección 3: Modelo y Métricas
- Descripción del pipeline de ML
- Métricas de evaluación (RMSE, MAE, R²)
- Gráfico Predicho vs Real
- Coeficientes del modelo (importancia de características)

#### 🔮 Sección 4: Predicción de Precio
- Formulario interactivo
- Predicción en tiempo real
- Intervalo de confianza (±12%)
- Resumen de la vivienda analizada

---

### Opción 3: Predicción desde CLI

Usa el modelo entrenado para predicciones individuales:

```bash
python model/predict.py
```

**Ejemplo de uso:**
```
==================================================
  PREDICCIÓN DE PRECIO DE VIVIENDA
==================================================
Tamaño en m²: 120
Número de habitaciones: 3
Número de baños: 2
Ubicación (Centro/Norte/Sur/Este/Oeste/Periferia): Centro
Antigüedad en años: 5

────────────────────────────────────────
  Precio estimado  : 285,400 €
  Rango mínimo     : 251,152 €
  Rango máximo     : 319,648 €
────────────────────────────────────────
```

---

## 📁 Estructura del Proyecto

```
house-price-prediction/
│
├── data/                           # Datos
│   ├── generate_data.py           # Script de generación de datos
│   └── housing.csv                # Dataset (generado automáticamente)
│
├── model/                          # Modelos y entrenamiento
│   ├── train_model.py             # Pipeline completo de entrenamiento
│   ├── predict.py                 # Funciones de predicción
│   └── modelo_viviendas.pkl       # Modelo entrenado serializado
│
├── graficos/                       # Visualizaciones generadas
│   ├── distribucion_precios.png
│   ├── tamano_vs_precio.png
│   ├── heatmap_correlacion.png
│   └── predicho_vs_real.png
│
├── app.py                          # Aplicación web Streamlit
├── main.py                         # Script principal (pipeline completo)
├── requirements.txt                # Dependencias del proyecto
└── README.md                       # Este archivo
```

---

## 🔬 Metodología del Modelo

### 1. Generación de Datos Sintéticos

El dataset se genera con correlaciones realistas:

```python
# Precio base calculado con correlaciones realistas
precio = (
    tamano_m2 * 1500         # 1,500 €/m²
    + habitaciones * 8000    # 8,000 € por habitación
    + banos * 5000           # 5,000 € por baño
    - antiguedad * 1200      # Depreciación anual
    + factor_ubicacion * 40000
    + ruido_aleatorio
)
```

### 2. Limpieza de Datos

**Eliminación de nulos:**
- Filas con valores faltantes en cualquier columna

**Eliminación de outliers:**
- Método IQR (Rango Intercuartílico)
```python
Q1 = df["precio"].quantile(0.25)
Q3 = df["precio"].quantile(0.75)
IQR = Q3 - Q1
límites = [Q1 - 1.5*IQR, Q3 + 1.5*IQR]
```

### 3. Pipeline de Preprocesamiento

```python
ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), columnas_numericas),
        ('cat', OneHotEncoder(), columnas_categoricas)
    ]
) → LinearRegression()
```

**Ventajas del pipeline:**
- ✅ Evita data leakage
- ✅ Garantiza el mismo preprocesamiento en entrenamiento y predicción
- ✅ Facilita la serialización del modelo completo

### 4. Modelo: Regresión Lineal

**¿Por qué Regresión Lineal?**
- ✅ **Interpretable**: Coeficientes claros por característica
- ✅ **Rápida**: Entrenamiento e inferencia eficientes
- ✅ **Apropiada**: Dataset con correlaciones lineales
- ✅ **Base sólida**: Benchmark para modelos más complejos

**Ecuación del modelo:**
```
Precio = β₀ + β₁(tamaño) + β₂(habitaciones) + β₃(baños) 
         + β₄(antigüedad) + ∑βᵢ(ubicación_dummy)
```

### 5. Evaluación del Modelo

| Métrica | Valor Típico | Interpretación |
|---------|--------------|----------------|
| **RMSE** | ~24,000 € | Error cuadrático medio (penaliza errores grandes) |
| **MAE** | ~18,000 € | Error absoluto medio (interpretable directamente) |
| **R²** | ~0.95 | El modelo explica el 95% de la variabilidad del precio |

**División de datos:**
- 80% entrenamiento (724 muestras)
- 20% prueba (181 muestras)
- `random_state=42` para reproducibilidad

---

## 📊 Resultados y Visualizaciones

### Gráfico 1: Distribución de Precios
Histograma con curva KDE mostrando la distribución de precios del dataset.

### Gráfico 2: Tamaño vs Precio
Scatter plot con código de colores por ubicación, mostrando la relación positiva entre tamaño y precio.

### Gráfico 3: Heatmap de Correlación
Matriz de correlación entre variables numéricas:
- `tamano_m2` tiene la correlación más fuerte con precio (~0.85)
- `habitaciones` y `banos` también correlacionan positivamente
- `antiguedad` correlaciona negativamente

### Gráfico 4: Predicho vs Real
Scatter plot que muestra la precisión del modelo con línea de predicción perfecta.

---

## 💡 Ejemplos de Uso del Modelo

### Ejemplo 1: Vivienda en el Centro

```python
from model.predict import predecir_precio_con_intervalo

resultado = predecir_precio_con_intervalo(
    tamano_m2=100,
    habitaciones=3,
    banos=2,
    ubicacion="Centro",
    antiguedad=10
)

print(f"Precio estimado: {resultado['precio']:,} €")
# Salida: Precio estimado: 265,800 €
```

### Ejemplo 2: Vivienda en la Periferia

```python
resultado = predecir_precio_con_intervalo(
    tamano_m2=150,
    habitaciones=4,
    banos=2,
    ubicacion="Periferia",
    antiguedad=25
)

print(f"Precio estimado: {resultado['precio']:,} €")
# Salida: Precio estimado: 198,500 €
```

---

## 🧪 Validación del Modelo

### Métricas en Conjunto de Prueba

**RMSE (Root Mean Squared Error):**
- Valor: ~24,000 €
- Interpretación: El error promedio es de aproximadamente 24,000 €
- Penaliza más los errores grandes

**MAE (Mean Absolute Error):**
- Valor: ~18,000 €
- Interpretación: En promedio, las predicciones difieren por 18,000 € del valor real

**R² (Coeficiente de Determinación):**
- Valor: ~0.95
- Interpretación: El modelo explica el 95% de la variabilidad en los precios
- Excelente ajuste para un modelo lineal

### Interpretación de Coeficientes

Los coeficientes del modelo (después de normalización) indican la importancia relativa:

```
Característica            Coeficiente      Impacto
─────────────────────────────────────────────────
tamano_m2                 +45,000 €        Alto
ubicacion_Centro          +38,000 €        Alto
habitaciones              +22,000 €        Medio
banos                     +15,000 €        Medio
ubicacion_Norte           +12,000 €        Medio
antiguedad                -18,000 €        Medio (negativo)
ubicacion_Periferia       -25,000 €        Alto (negativo)
```

**Insights:**
- El tamaño es el predictor más importante
- La ubicación en el Centro aumenta significativamente el precio
- La antigüedad reduce el precio como se esperaba
- La ubicación en Periferia tiene el mayor impacto negativo

---

## 🔮 Mejoras Futuras

### Corto Plazo
- [ ] Implementar validación cruzada (k-fold CV)
- [ ] Comparar con otros modelos (Random Forest, XGBoost, Ridge)
- [ ] Agregar análisis de residuos más detallado
- [ ] Incluir feature engineering (interacciones entre variables)

### Mediano Plazo
- [ ] Deployment en la nube (Heroku, AWS, Streamlit Cloud)
- [ ] API REST con FastAPI para predicciones
- [ ] Testing automatizado con pytest
- [ ] CI/CD con GitHub Actions

### Largo Plazo
- [ ] Integración con datos reales (web scraping de portales inmobiliarios)
- [ ] Modelo de series temporales para predicción de tendencias
- [ ] Sistema de recomendación de viviendas
- [ ] Dashboard de Business Intelligence con Power BI/Tableau

---

## 🤝 Contribuciones

Las contribuciones son bienvenidas. Por favor:

1. Fork el proyecto
2. Crea una rama (`git checkout -b feature/AmazingFeature`)
3. Commit tus cambios (`git commit -m 'Add some AmazingFeature'`)
4. Push a la rama (`git push origin feature/AmazingFeature`)
5. Abre un Pull Request

---

## 📄 Licencia

Este proyecto es de código abierto y está disponible bajo la licencia MIT.

---

## 👤 Autor

**Enrique Alvarino**

Data Analyst | Python | Machine Learning

- 💼 LinkedIn: [Enrique Alvarino](https://www.linkedin.com/in/abdenago-enrique-alvarino-medina-a1882814b/)
- 🐙 GitHub: [@AlvarinoAeaM](https://github.com/AlvarinoAeaM)
- 📧 Email: alvarinomedina@gmail.com

---

## 🙏 Agradecimientos

- **scikit-learn** - Framework de Machine Learning
- **Streamlit** - Framework web interactivo
- **Pandas & NumPy** - Manipulación y análisis de datos
- **Matplotlib & Seaborn** - Visualizaciones
- La comunidad de Data Science y Python

---

## 📚 Referencias y Recursos

### Documentación Oficial
- [scikit-learn: Linear Regression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [Pandas User Guide](https://pandas.pydata.org/docs/user_guide/index.html)

### Conceptos Aplicados
- **Regresión Lineal Múltiple**: Modelo estadístico para predecir variables continuas
- **Pipeline de scikit-learn**: Encadenamiento de transformadores y estimadores
- **StandardScaler**: Normalización de variables (media=0, std=1)
- **OneHotEncoder**: Encoding de variables categóricas
- **IQR Method**: Detección de outliers con rango intercuartílico

---

⭐ **Si este proyecto te fue útil, considera darle una estrella en GitHub!**

---

**Última actualización:** Febrero 2026

**Versión:** 1.0.0
