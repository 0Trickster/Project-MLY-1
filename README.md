# Spotify Track Analyzer — Machine Learning

Proyecto académico semestral de **Machine Learning aplicado al análisis y clasificación de la popularidad de canciones de Spotify**. El repositorio reúne el proceso de preparación de datos, análisis exploratorio, experimentación con modelos supervisados y no supervisados, optimización de hiperparámetros y una aplicación interactiva para generar predicciones.

> **Asignaturas:** Machine Learning (MLY1101) y Gestión de Proyectos de Datos (SCY1102) 
>
> **Sección:** MLY1101-002D y SCY1102-002D
>
> **Institución:** Duoc UC  
>
> **Integrantes:** Abel Aravena, Benjamín Aravena y Gabriel Castillo

---

## Tabla de contenidos

- [Descripción general](#descripción-general)
- [Objetivos](#objetivos)
- [Dataset y variables](#dataset-y-variables)
- [Flujo de trabajo](#flujo-de-trabajo)
- [Modelos desarrollados](#modelos-desarrollados)
- [Resultados destacados](#resultados-destacados)
- [Aplicación: Spotify Track Analyzer](#aplicación-spotify-track-analyzer)
- [Estructura del repositorio](#estructura-del-repositorio)
- [Instalación y ejecución](#instalación-y-ejecución)
- [Metodología de trabajo utilizada](#metodología-de-trabajo-utilizada)
- [Archivos de datos y artefactos](#archivos-de-datos-y-artefactos)
- [Tecnologías utilizadas](#tecnologías-utilizadas)
- [Herramientas de control y gestión](#herramientas-de-control-y-gestión)
- [Estrategia de trabajo y convenciones Git](#estrategia-de-trabajo-y-convenciones-git)
- [Impacto ético y legal](#impacto-ético-y-legal)
- [Consideraciones y limitaciones](#consideraciones-y-limitaciones)

---

## Descripción general

El proyecto utiliza datos de canciones de Spotify para estudiar la relación entre sus características musicales y su popularidad. A partir del dataset se desarrollan dos enfoques supervisados:

- **Clasificación:** asignar cada canción a una de cinco categorías ordinales de popularidad.
- **Regresión:** estimar el valor numérico de popularidad de una canción.

Además, se exploran estructuras y agrupaciones de canciones mediante técnicas de aprendizaje no supervisado. Finalmente, se integra un modelo de clasificación LightGBM optimizado en una aplicación construida con Streamlit, que permite evaluar canciones individualmente o procesar catálogos completos mediante archivos CSV.

El repositorio contiene notebooks separados por etapa y algoritmo, archivos de datos intermedios, utilidades reutilizables, artefactos serializados y un informe ejecutivo en HTML.

## Objetivos

1. Comprender la estructura, distribución y calidad de los datos musicales.
2. Limpiar y transformar los datos para su utilización en algoritmos de Machine Learning.
3. Construir nuevas características que aporten información al análisis.
4. Explorar los datos mediante PCA y algoritmos de clustering (no supervisados).
5. Entrenar y comparar distintos modelos de clasificación y regresión.
6. Evaluar los modelos mediante validación cruzada y métricas apropiadas para cada tarea.
7. Optimizar hiperparámetros en los experimentos correspondientes.
8. Implementar una interfaz que permita utilizar el modelo de clasificación seleccionado.

Este proyecto generaría valor para productores musicales, cantautores, compositores y directores A&R (Artistas y Repertorio) en la industria del entretenimiento, ofreciéndoles insumos informados para la toma de decisiones e inversión.

## Dataset y variables

El proyecto trabaja con un dataset de canciones de Spotify. El archivo original incluido en el repositorio es `dataset/Spotify_Crudo.csv`.

Entre las variables disponibles se encuentran:

| Grupo | Variables de ejemplo |
|---|---|
| Identificación y descripción | `artists`, `album_name`, `track_name`, `track_genre`, `track_id` |
| Características de audio | `danceability`, `energy`, `key`, `loudness`, `mode`, `speechiness`, `acousticness`, `instrumentalness`, `liveness`, `valence`, `tempo` |
| Duración | `duration_ms` y la característica derivada `duration_min` |
| Popularidad | `popularity` y la categoría derivada `popularity_category` |

### Variable objetivo de clasificación

A partir de `popularity` se construye `popularity_category`, una variable ordinal con cinco niveles:

| Código | Categoría |
|---:|---|
| 0 | Muy baja |
| 1 | Baja |
| 2 | Media |
| 3 | Alta |
| 4 | Muy alta |

### Variables derivadas

Durante la ingeniería de características se incorpora `duration_min`, calculada a partir de la duración original:

```python
duration_min = duration_ms / 60000
```

También se crea `duration_category`, con las categorías ordenadas de la siguiente manera:

`Corta < Media < Larga < Muy larga`

---

## Flujo de trabajo

El desarrollo se organiza en las siguientes etapas:

```text
                 Spotify_Crudo.csv
                         │
                         ▼
              Análisis exploratorio (EDA)
                         │
                         ▼
                  Limpieza de datos
                         │
                         ▼
             Detección y tratamiento
                 de valores atípicos
                         │
                         ▼
                    Winsorización
                         │
                         ▼
             Ingeniería de características
                         │
                         ▼
                  Preprocesamiento
                         │
             ┌───────────┼───────────┐
             ▼           ▼           ▼
          General   Clasificación  Regresión
                         │
                    SMOTE solo
                  en entrenamiento
             └───────────┼───────────┘
                         ▼
               Análisis y modelamiento
                 ┌───────┴───────┐
                 ▼               ▼
            No supervisado   Supervisado
             PCA / Clusters  Clasificación /
                             Regresión
                 │               │
                 └───────┬───────┘
                         ▼
               Evaluación y análisis
                         │
                         ▼
             Modelo LightGBM optimizado
                         │
                         ▼
                Aplicación Streamlit
```

### 1. Análisis exploratorio de datos (EDA)

Notebook: `notebooks/01_EDA.ipynb`

Se realiza una inspección inicial para comprender el dataset y evaluar su calidad. El análisis contempla:

- Estructura, dimensiones y tipos de datos.
- Estadística descriptiva de las variables.
- Distribuciones y visualizaciones.
- Análisis de variables categóricas y numéricas.
- Valores faltantes y registros duplicados.
- Relaciones entre variables y distribución de popularidad.
- Identificación inicial de posibles valores atípicos.

### 2. Limpieza y tratamiento de datos

Notebook: `notebooks/02_Limpieza.ipynb`

Se prepara el dataset para las etapas posteriores mediante:

- Inspección de registros y columnas.
- Eliminación de variables consideradas no relevantes para el modelamiento.
- Identificación y tratamiento de valores nulos.
- Detección y eliminación de registros duplicados.
- Análisis de valores atípicos.
- Winsorización para limitar valores extremos sin eliminar las observaciones correspondientes.

El dataset resultante de la winsorización se almacena en `dataset/Spotify_Winsorizado.csv`.

### 3. Ingeniería de características

Notebook: `notebooks/03_Ingenieria_Caracteristicas.ipynb`

Se generan variables derivadas para facilitar el análisis y el entrenamiento:

- Conversión de `duration_ms` a `duration_min`.
- Construcción de `duration_category` a partir de la duración.
- Creación de `popularity_category` a partir de la popularidad numérica.

El resultado se guarda en `dataset/spotify_engineering.csv`.

### 4. Preprocesamiento

Notebook: `notebooks/04_Preprocesamiento.ipynb`

Se preparan los datos para los distintos enfoques de modelamiento. Se utiliza un `ColumnTransformer` con transformaciones diferenciadas según el tipo de variable:

| Tipo de variable | Transformación |
|---|---|
| Categóricas de alta cardinalidad | `BinaryEncoder` |
| Ordinales | `OrdinalEncoder` y escalamiento |
| Numéricas | `StandardScaler` |

El preprocesamiento también contempla:

- Definición explícita del orden de las categorías ordinales.
- Separación de variables predictoras y objetivos.
- División de los datos en entrenamiento y prueba.
- Preparación de conjuntos específicos para clasificación, regresión y análisis general.
- Aplicación de **SMOTE exclusivamente al conjunto de entrenamiento de clasificación**, para abordar el desbalance de clases. El conjunto de prueba se conserva sin ese sobremuestreo.

Los archivos generados se guardan en `dataset/` con los sufijos `general`, `clasificacion` y `regresion`.

---

## Modelos desarrollados

Los experimentos se encuentran organizados en notebooks independientes. Se utilizan métricas y procedimientos de evaluación acordes con cada tarea.

### Aprendizaje no supervisado

Directorio: `notebooks/modelos_no_supervisados/`

| Notebook | Técnica | Propósito |
|---|---|---|
| `05_Análisis_PCA.ipynb` | PCA | Reducir la dimensionalidad y generar representaciones de los datos. |
| `06_K-means.ipynb` | K-means | Explorar agrupaciones de canciones y analizar sus perfiles. |
| `07_DBSCAN.ipynb` | DBSCAN | Identificar agrupaciones basadas en densidad y observaciones que no pertenecen a un cluster. |
| `18_Busqueda_hiperparametros_no_supervisado.ipynb` | K-means y DBSCAN | Explorar configuraciones y evaluar agrupaciones con distintas métricas. |

En los experimentos de clustering se consideran herramientas de evaluación como:

- Inercia y método del codo.
- Silhouette Score.
- Calinski-Harabasz.
- Davies-Bouldin.
- Análisis e interpretación de los perfiles de los clusters.

PCA se utiliza como técnica de reducción de dimensionalidad y representación de los datos para los análisis posteriores.

### Clasificación supervisada

Directorio: `notebooks/modelos_supervisados/clasificación/`

El objetivo es predecir `popularity_category` a partir de las características de las canciones.

| Notebook | Algoritmo | Trabajo realizado |
|---|---|---|
| `08_Random_Forest.ipynb` | Random Forest Classifier | Comparación de configuraciones y búsqueda de hiperparámetros. |
| `09_KNN.ipynb` | K-Nearest Neighbors | Comparación de configuraciones de vecinos y evaluación mediante F1-Macro. |
| `10_Naive_Bayes.ipynb` | Gaussian Naive Bayes | Entrenamiento, validación y evaluación del clasificador. |
| `11_SVM.ipynb` | Support Vector Machine | Entrenamiento y evaluación de un clasificador SVM lineal. |
| `16_XGBoost.ipynb` | XGBoost Classifier | Optimización, evaluación e interpretación de variables. |
| `17_LightGBM.ipynb` | LightGBM Classifier | Búsqueda de hiperparámetros, entrenamiento definitivo y evaluación. |

Entre las métricas utilizadas en los experimentos se encuentran:

- Accuracy.
- Balanced Accuracy.
- Precision.
- Recall.
- F1-Score y F1-Macro.
- Matrices de confusión y reportes de clasificación.

La utilización de F1-Macro permite observar el rendimiento entre las distintas clases sin dejar que las categorías más numerosas dominen por completo la evaluación.

### Regresión supervisada

Directorio: `notebooks/modelos_supervisados/regresión/`

En estos experimentos se busca estimar la variable numérica `popularity`.

| Notebook | Algoritmo |
|---|---|
| `12_Regresión_lineal_múltiple.ipynb` | Regresión Lineal Múltiple |
| `13_Decision_tree_regressor.ipynb` | Decision Tree Regressor |
| `14_Random_Forest_regressor.ipynb` | Random Forest Regressor |
| `15_SVR.ipynb` | Support Vector Regression |

Para evaluar los modelos se utilizan:

- **MAE:** error absoluto medio.
- **MSE:** error cuadrático medio.
- **RMSE:** raíz del error cuadrático medio.
- **R²:** coeficiente de determinación.

Los notebooks incluyen validación cruzada, evaluación sobre el conjunto de prueba y análisis complementarios, como comparación entre valores reales y predichos e importancia de variables, según el algoritmo.

---

## Resultados destacados

### LightGBM optimizado

El proyecto incluye un modelo `LGBMClassifier` optimizado mediante búsqueda de hiperparámetros. La configuración registrada considera, entre otros, `n_estimators`, `num_leaves`, `learning_rate`, `max_depth`, `min_child_samples`, `colsample_bytree`, `subsample`, `reg_alpha` y `reg_lambda`.

En la evaluación registrada en el notebook `17_LightGBM.ipynb` se obtuvo:

| Métrica | Resultado |
|---|---:|
| F1-Macro | **0,6732** |
| Accuracy | 0,73 |
| Registros evaluados | 22.685 |

El reporte de clasificación registrado presenta los siguientes resultados:

| Categoría | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Muy baja (0) | 0,81 | 0,80 | 0,80 | 6.742 |
| Baja (1) | 0,69 | 0,72 | 0,70 | 6.615 |
| Media (2) | 0,70 | 0,73 | 0,71 | 6.615 |
| Alta (3) | 0,71 | 0,59 | 0,64 | 2.522 |
| Muy alta (4) | 0,66 | 0,40 | 0,50 | 191 |

Estos valores corresponden a la ejecución almacenada en el notebook y pueden variar si se modifican los datos, las versiones de las bibliotecas o los parámetros del entrenamiento.

**Interpretación:** el rendimiento no es uniforme entre las categorías. En particular, la categoría «Muy alta» presenta menor recall que las categorías con mayor cantidad de observaciones. Por ello, el F1-Macro y las métricas por clase son importantes para interpretar el desempeño y no depender únicamente del accuracy.

> Los resultados anteriores corresponden a la evaluación registrada de LightGBM. El cual al compararse con los otros modelos supervisados desarrollados resultó ser el de mejor precisión para predecir correctamente la popularidad de un track musical, en clasificaciones del 0 (muy baja) a 4 (muy alta).

---

## Aplicación: Spotify Track Analyzer

Archivo principal: `app.py`

El repositorio incorpora una aplicación web desarrollada con **Streamlit**, que utiliza el modelo LightGBM optimizado y el preprocesador serializado para generar estimaciones de popularidad.

<details>
<summary><strong>Funcionalidades de la aplicación</strong></summary>

### Predicción individual

Permite ingresar las características de una canción mediante un formulario:

- Género musical.
- Duración en minutos y categoría de duración.
- Danceability.
- Energy.
- Valence.
- Acousticness.
- Speechiness.
- Instrumentalness.
- Liveness.
- Loudness.
- Tempo.
- Tonalidad.
- Modalidad.

Al ejecutar la predicción, la aplicación presenta:

- Categoría de popularidad estimada.
- Código de la clase predicha.
- Probabilidad de la clase ganadora.
- Distribución de probabilidades para las cinco categorías.
- Una interpretación orientativa del resultado.

### Predicción por lote

Permite cargar un archivo CSV para evaluar varias canciones en una sola operación.

La aplicación:

1. Comprueba que estén presentes las 14 variables predictoras requeridas.
2. Aplica el preprocesador utilizado durante el entrenamiento.
3. Genera las categorías predichas y sus probabilidades.
4. Presenta un resumen de la distribución de resultados.
5. Permite revisar los registros procesados.
6. Permite descargar un CSV con las predicciones y probabilidades de cada categoría.

También se puede descargar una plantilla CSV con las columnas requeridas.

</details>

### Consideraciones para utilizar la aplicación

El archivo de entrada debe contener estas 14 columnas:

```text
track_genre
duration_category
danceability
energy
key
loudness
mode
speechiness
acousticness
instrumentalness
liveness
valence
tempo
duration_min
```

`duration_category` debe utilizar las categorías en español empleadas durante el entrenamiento: `Corta`, `Media`, `Larga` y `Muy larga`.

Las columnas adicionales del CSV se conservan en el archivo de salida, pero no se utilizan como variables predictoras.

La aplicación utiliza los siguientes artefactos:

```text
outputs/
├── modelo_lightgbm_optimizado.pkl
└── preprocesador_spotify.pkl
```

---

## Estructura del repositorio

```text
Project-MLY-1/
│
├── app.py
├── requirements.txt
├── README.md
│
├── .streamlit/
│   └── config.toml
│
├── dataset/
│   ├── GUI_Datos_de_prueba.csv
│   ├── Spotify_Crudo.csv
│   ├── Spotify_Winsorizado.csv
│   ├── spotify_engineering.csv
│   ├── Spotify_train_preprocesado_general.csv
│   ├── Spotify_test_preprocesado_general.csv
│   ├── Spotify_train_preprocesado_clasificacion.csv
│   ├── Spotify_test_preprocesado_clasificacion.csv
│   ├── Spotify_train_preprocesado_regresion.csv
│   └── Spotify_test_preprocesado_regresion.csv
│
├── notebooks/
│   ├── 01_EDA.ipynb
│   ├── 02_Limpieza.ipynb
│   ├── 03_Ingenieria_Caracteristicas.ipynb
│   ├── 04_Preprocesamiento.ipynb
│   ├── 05_Análisis_PCA.ipynb
│   │
│   ├── modelos_no_supervisados/
│   │   ├── 06_K-means.ipynb
│   │   ├── 07_DBSCAN.ipynb
│   │   └── 18_Busqueda_hiperparametros_no_supervisado.ipynb
│   │
│   └── modelos_supervisados/
│       ├── clasificación/
│       │   ├── 08_Random_Forest.ipynb
│       │   ├── 09_KNN.ipynb
│       │   ├── 10_Naive_Bayes.ipynb
│       │   ├── 11_SVM.ipynb
│       │   ├── 16_XGBoost.ipynb
│       │   └── 17_LightGBM.ipynb
│       │
│       └── regresión/
│           ├── 12_Regresión_lineal_múltiple.ipynb
│           ├── 13_Decision_tree_regressor.ipynb
│           ├── 14_Random_Forest_regressor.ipynb
│           └── 15_SVR.ipynb
│
├── outputs/
│   ├── modelo_lightgbm_optimizado.pkl
│   └── preprocesador_spotify.pkl
│
├── reports/
│   └── Informe_ejecutivo.html
│
└── utils/
    ├── c_datos.py
    ├── det_outliers.py
    ├── eda_utils.py
    ├── est_descriptiva.py
    ├── rel_variables.py
    └── vis_descriptiva.py
```

---

## Instalación y ejecución

### 1. Clonar el repositorio

```bash
git clone <URL_DEL_REPOSITORIO>
cd Project-MLY-1
```

### 2. Crear un entorno virtual (recomendado)

```bash
python -m venv venv
```

Activar el entorno:

**Windows (PowerShell):**

```powershell
.\venv\Scripts\Activate.ps1
```

**Windows (CMD):**

```cmd
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 3. Instalar dependencias

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Verificar los artefactos

Antes de iniciar la aplicación, comprobar que existan:

```text
outputs/modelo_lightgbm_optimizado.pkl
outputs/preprocesador_spotify.pkl
```

También debe estar disponible `dataset/spotify_engineering.csv`, utilizado por la aplicación para obtener los géneros musicales.

### 5. Ejecutar Streamlit

Desde la carpeta raíz del proyecto:

```bash
streamlit run app.py
```

Streamlit mostrará en la terminal la dirección local para abrir la aplicación en el navegador.

---

## Metodología de trabajo utilizada

Para la ejecución de este proyecto se ha seleccionado la metodología **CRISP-DM** (Cross Industry Standard Process for Data Mining). La justificación es la siguiente:

- CRISP-DM es el marco metodológico más utilizado en proyectos de análisis y Machine Learning gracias a su enfoque estructurado en 6 fases iterativas que abarcan desde el entendimiento del negocio hasta el despliegue.
- A diferencia de la metodología cascada tradicional, CRISP-DM permite retroceder entre fases. Por ejemplo, al evaluar un modelo, si los resultados no cumplen los criterios de calidad o presentan sesgos, es posible retornar a la preparación de los datos para reajustar las variables.
- CRISP-DM prioriza la comprensión profunda del negocio y de los datos en sus dos primeras fases. Esto es crucial para identificar de forma temprana los sesgos de popularidad histórica y la subjetividad de las métricas de audio analizados dentro de este mismo documento.

---

## Archivos de datos y artefactos

| Archivo o directorio | Descripción |
|---|---|
| `Spotify_Crudo.csv` | Dataset original incluido en el repositorio. |
| `Spotify_Winsorizado.csv` | Dataset después del tratamiento de valores atípicos. |
| `spotify_engineering.csv` | Dataset con las características derivadas. |
| `*_preprocesado_general.csv` | Conjuntos preparados para análisis general. |
| `*_preprocesado_clasificacion.csv` | Conjuntos preparados para clasificación; el entrenamiento incorpora SMOTE. |
| `*_preprocesado_regresion.csv` | Conjuntos preparados para regresión. |
| `modelo_lightgbm_optimizado.pkl` | Modelo de clasificación serializado para la aplicación. |
| `preprocesador_spotify.pkl` | Preprocesador serializado para transformar los datos de entrada. |
| `Informe_ejecutivo.html` | Informe ejecutivo del dataset. |

Los archivos `.pkl` están contemplados en `.gitignore`. Por lo tanto, si se clona el repositorio desde un remoto que no los incluya, será necesario obtener los artefactos por el medio definido por el equipo o generarlos nuevamente antes de ejecutar la aplicación.

---

## Tecnologías utilizadas

Las dependencias principales se encuentran declaradas en `requirements.txt`.

| Tecnología | Uso dentro del proyecto |
|---|---|
| Python | Lenguaje principal. |
| Pandas y NumPy | Manipulación y procesamiento de datos. |
| Matplotlib y Seaborn | Visualización y análisis exploratorio. |
| Plotly | Visualizaciones interactivas. |
| SciPy | Herramientas estadísticas y distribuciones para búsquedas. |
| Scikit-learn | Preprocesamiento, validación, métricas y modelos de Machine Learning. |
| Category Encoders | Codificación binaria de variables categóricas. |
| Imbalanced-learn | Balanceo de clases mediante SMOTE. |
| XGBoost | Modelo de clasificación XGBoost. |
| LightGBM | Modelo de clasificación LightGBM. |
| Joblib | Serialización y carga de artefactos. |
| Streamlit | Interfaz web para utilizar el modelo. |
| FG Data Profiling | Herramientas de perfilado de datos declaradas como dependencia. |
| OpenPyXL | Soporte para archivos Excel. |

---

## Herramientas de control y gestión

Para coordinar las actividades entre los tres integrantes del equipo y asegurar el cumplimiento del cronograma definido en la planificación, se implementó un ecosistema integrado de gestión y control compuesto por tres plataformas: 

- Trello (Gestión Ágil de Tareas): Tablero "Proyecto Spotify (SCY1102/MLY1101)" estructurado bajo flujo Kanban con tres estados principales: Lista de tareas (Backlog), En proceso y Hecho, con asignación explícita de responsables y etiquetas de seguimiento por entregable.
- GitHub (Control de Versiones y Trazabilidad Técnica): Gestión del código fuente en un repositorio bajo la metodología Trunk Based Development (TBD), utilizando ramas de trabajo con corta duración, revisión mediante Pull Requests y convenciones de commits semánticos (feature, docs, refactor).
- Excalidraw (Arquitectura y Flujo de Trabajo): Diagramación colaborativa para alinear al equipo respecto al flujo técnico de programación y los puntos de control del MVP.


---

## Estrategia de trabajo y convenciones Git

El desarrollo considera **Trunk-Based Development (TBD)**: se trabaja en cambios acotados mediante ramas de corta duración y se integran periódicamente a `main`, procurando mantener la rama principal estable.

Convención de ramas:

```text
feature/descripcion-corta
fix/descripcion-corta
docs/descripcion-corta
```

Ejemplos:

```text
feature/streamlit-gui
feature/model-training
fix/preprocessing
docs/update-readme
```

Para los mensajes de commit se utiliza la convención de Conventional Commits:

| Tipo | Uso |
|---|---|
| `feat:` | Incorporación de funcionalidades. |
| `fix:` | Corrección de errores. |
| `docs:` | Cambios de documentación. |
| `refactor:` | Reorganización del código sin cambiar su comportamiento. |
| `test:` | Incorporación o modificación de pruebas. |
| `ci:` | Configuración de integración continua. |
| `chore:` | Tareas de mantenimiento. |

Ejemplos:

```text
feat: add streamlit prediction interface
fix: correct preprocessing input columns
docs: update project README
refactor: organize data utilities
```

---

## Impacto ético y legal

Para garantizar la responsabilidad algorítmica y el cumplimiento normativo, se analizaron posibles sesgos, impactos éticos y mecanismos de mitigación del modelo a considerar.

- La popularidad de una canción no depende solo de sus características musicales. Factores como la promoción, aparición en playlists, publicidad, redes sociales, etc. pueden influir considerablemente en su nivel de reproducciones. Por lo tanto, existe el riesgo de que un modelo le dé peso a factores que en realidad están relacionados con la exposición previa que recibió una canción.
- Hacer que una canción sea valiosa únicamente por el valor monetario que puede producir a la vez impacta negativamente hacia la
creatividad y la innovación musical, los artistas no tendrían incentivo a producir y sólo repetirían lo que ya funcionó.
- Si los productores, compositores o directores artísticos se basaran solo en lo que el modelo les dice, un artista emergente con potencial podría ser ignorado y perder oportunidades de visibilidad y financiamiento por ser visto como alguien “fuera del círculo de ganancia”.
- Para que el modelo sea legítimo y cumpla la normativa que entrará en vigor en 2027 (Ley 21.719, Protección de datos personales), cuando el proyecto no requiera conocer la identidad o comportamiento individual de los usuarios, se deberá optar por uso de datos anonimizados.

Para mitigar estos efectos, se consideró lo siguiente:

- Descarte de variables no asociadas directamente a la canción, buscando que el modelo no se base en aspectos externos.
- Anonimizar datos para dar cumplimiento a la Ley N° 21.719 de Protección de datos personales.
- Y el más importante...
**El modelo es solo un apoyo, no una herramienta decisiva.**

Aplicar el concepto de HUMAN IN THE LOOP, El humano interviene directamente en cada ciclo de decisión o validación del modelo. El sistema no actúa de forma completamente autónoma.

No hay que dejar de lado el criterio humano dentro de este negocio, ya que la creatividad, la libertad de expresión y los sentimientos al componer, escribir o producir, son aspectos intrínsecos y auténticos dentro de la música, que ninguna máquina podrá predecir o replicar de la misma manera en que una persona lo hace. 


---

## Consideraciones y limitaciones

- Las predicciones representan estimaciones basadas en patrones aprendidos desde los datos utilizados para entrenar el modelo.
- La popularidad observada en el dataset no equivale necesariamente a reproducciones futuras ni a éxito comercial.
- El rendimiento puede variar frente a canciones, géneros o contextos que no estén suficientemente representados en los datos de entrenamiento.
- Las categorías de popularidad presentan distinta cantidad de observaciones. Por ello, se deben revisar las métricas por clase y no solamente el accuracy.
- El archivo CSV utilizado para predicción por lote debe respetar los nombres, tipos y categorías esperados por el preprocesador.
- El preprocesador y el modelo de la aplicación deben corresponder a la misma versión del flujo de entrenamiento.
- La aplicación es una herramienta de apoyo exploratorio. No reemplaza el criterio artístico, humano ni el análisis del contexto musical.

---

## Equipo

Proyecto desarrollado en un enfoque multidisciplinario entre las asignaturas **Machine Learning (MLY1101) y Gestión de Proyectos de Datos (SCY1102), Duoc UC** .

- Abel Aravena
- Benjamín Aravena
- Gabriel Castillo
