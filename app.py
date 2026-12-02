import hashlib
import io

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Spotify Track Analyzer",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="collapsed",
)

#Paleta de colores
VERDE = "#1DB954"  
VERDE_HOVER = "#1ED760"  
NEGRO_FONDO = "#121212"  
GRIS_TARJETA = "#181818" 
GRIS_ELEVADO = "#282828"  
GRIS_TEXTO = "#B3B3B3" 

st.markdown(
    f"""
    <style>
    .stApp {{
        background-color: {NEGRO_FONDO};
    }}
    [data-testid="stHeader"] {{
        background-color: rgba(18, 18, 18, 0.9);
    }}
    h1, h2, h3, h4 {{
        color: #FFFFFF !important;
        letter-spacing: -0.02em;
    }}
    p, label, [data-testid="stMarkdownContainer"] {{
        color: #EAEAEA;
    }}
    [data-testid="stCaptionContainer"] {{
        color: {GRIS_TEXTO};
    }}
    /* Tarjetas de métricas */
    [data-testid="stMetric"] {{
        background-color: {GRIS_TARJETA};
        border: 1px solid {GRIS_ELEVADO};
        padding: 16px;
        border-radius: 12px;
    }}
    [data-testid="stMetricValue"] {{
        color: {VERDE_HOVER};
    }}
    [data-testid="stMetricLabel"] {{
        color: {GRIS_TEXTO};
    }}
    /* Pestañas */
    [data-testid="stTabs"] button[aria-selected="true"] {{
        color: {VERDE_HOVER} !important;
        border-bottom-color: {VERDE_HOVER} !important;
    }}
    /* Contenedor del formulario */
    [data-testid="stForm"] {{
        background-color: {GRIS_TARJETA};
        border: 1px solid {GRIS_ELEVADO};
        border-radius: 14px;
        padding: 22px;
    }}
    /* Botón principal estilo píldora Spotify */
    div.stButton > button[kind="primary"],
    div.stFormSubmitButton > button[kind="primary"] {{
        background-color: {VERDE} !important;
        color: #000000 !important;
        border: none !important;
        font-weight: 700 !important;
        border-radius: 500px !important;
        padding: 0.6rem 1.5rem !important;
        transition: transform 0.1s ease, background-color 0.2s ease;
    }}
    div.stButton > button[kind="primary"]:hover,
    div.stFormSubmitButton > button[kind="primary"]:hover {{
        background-color: {VERDE_HOVER} !important;
        color: #000000 !important;
        transform: scale(1.01);
    }}
    /* Subida de archivos y tablas */
    [data-testid="stFileUploader"] {{
        background-color: {GRIS_TARJETA};
        border: 1px dashed #404040;
        border-radius: 12px;
        padding: 10px;
    }}
    [data-testid="stDataFrame"] {{
        border: 1px solid {GRIS_ELEVADO};
        border-radius: 10px;
    }}
    hr {{
        border-color: {GRIS_ELEVADO};
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

MAPEO_INVERSO = {
    0: "Muy baja",
    1: "Baja",
    2: "Media",
    3: "Alta",
    4: "Muy alta",
}

NOMBRES_TONALIDAD = {
    0: "C", 1: "C♯ / D♭", 2: "D", 3: "D♯ / E♭", 4: "E", 5: "F",
    6: "F♯ / G♭", 7: "G", 8: "G♯ / A♭", 9: "A", 10: "A♯ / B♭", 11: "B",
}

COLUMNAS_REQUERIDAS = [
    "track_genre", "duration_category", "danceability", "energy", "key",
    "loudness", "mode", "speechiness", "acousticness", "instrumentalness",
    "liveness", "valence", "tempo", "duration_min",
]

DESCRIPCIONES = {
    "Danceability": "Qué tan adecuada resulta la pista para bailar, según sus características rítmicas.",
    "Energy": "Intensidad y actividad percibida de la pista.",
    "Valence": "Medida asociada a la positividad musical percibida.",
    "Acousticness": "Confianza del modelo de audio en que la pista sea acústica.",
    "Speechiness": "Presencia de palabras habladas en la pista.",
    "Instrumentalness": "Indicio de que la pista no contiene voces.",
    "Liveness": "Indicio de que la grabación corresponde a una presentación en vivo.",
    "Loudness": "Volumen general de la pista, expresado en decibelios (dB).",
    "Tempo": "Velocidad estimada de la pista, expresada en beats por minuto (BPM).",
}


@st.cache_resource
def cargar_artefactos():
    preprocesador = joblib.load("outputs/preprocesador_spotify.pkl")
    modelo = joblib.load("outputs/modelo_lightgbm_optimizado.pkl")
    return preprocesador, modelo


@st.cache_data
def cargar_generos():
    df_ref = pd.read_csv("dataset/spotify_engineering.csv", usecols=["track_genre"])
    return sorted(df_ref["track_genre"].dropna().unique().tolist())


def nombre_clase(clase):
    return MAPEO_INVERSO.get(int(clase), str(clase))


def preparar_dataframe(df_raw, preprocesador):
    """Aplica exactamente el preprocesamiento guardado durante el entrenamiento."""
    transformado = preprocesador.transform(df_raw[COLUMNAS_REQUERIDAS])
    nombres = preprocesador.get_feature_names_out()
    return pd.DataFrame(transformado, columns=nombres, index=df_raw.index)


def interpretar_resultado(categoria, probabilidad):
    """Texto orientativo; no representa una recomendación financiera ni garantiza éxito."""
    if categoria in ("Alta", "Muy alta"):
        lectura = "El modelo asigna la mayor probabilidad a una categoría de popularidad elevada."
    elif categoria == "Media":
        lectura = "El modelo sitúa la pista en una categoría intermedia de popularidad."
    else:
        lectura = "El modelo asigna la mayor probabilidad a una categoría de popularidad baja."

    if probabilidad < 0.45:
        matiz = "La probabilidad de la categoría ganadora es limitada; conviene revisar el resto de la distribución."
    elif probabilidad < 0.70:
        matiz = "La categoría ganadora destaca, aunque existe incertidumbre entre las demás categorías."
    else:
        matiz = "La categoría ganadora concentra una proporción alta de la probabilidad estimada por el modelo."

    return (
        f"{lectura} {matiz} <strong>Recuerda que esta estimación es probabilística y puede contener errores. "
        f"Tómala solo como un antecedente complementario y prioriza siempre tu criterio artístico y humano.</strong>"
    )

try:
    preprocesador, modelo = cargar_artefactos()
    lista_generos = cargar_generos()
except FileNotFoundError as error:
    st.error(f"No se encontró un archivo necesario para iniciar la aplicación: {error}")
    st.info("Verifica que existan los directorios outputs/ y dataset/ junto a app.py.")
    st.stop()
except Exception as error:
    st.error(f"No fue posible cargar el modelo o el preprocesador: {error}")
    st.stop()

st.markdown(
    f"""
    <div style="padding: 8px 0 18px 0;">
      <div style="display:flex; align-items:center; gap:16px;">
        <div style="
            background-color: {VERDE};
            box-shadow: 0 4px 14px rgba(29, 185, 84, 0.35);
            width: 56px;
            height: 56px;
            border-radius: 50%;
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        ">
          <svg width="28" height="28" viewBox="0 0 24 24" fill="none"
               stroke="#000000" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round">
            <path d="M9 18V5l12-2v13"></path>
            <circle cx="6" cy="18" r="3"></circle>
            <circle cx="18" cy="16" r="3"></circle>
          </svg>
        </div>
        <div>
          <h1 style="margin:0; font-size:2.1rem;">Spotify Track Analyzer</h1>
          <p style="margin:4px 0 0 0; color:{VERDE_HOVER}; font-weight:500;">
            Evaluación de popularidad musical mediante Machine Learning (LightGBM)
          </p>
        </div>
      </div>
      <p style="max-width:900px; margin-top:14px; color:#B3B3B3;">
        Explora cómo las características musicales de una pista se relacionan con
        las categorías de popularidad aprendidas por el modelo. Una herramienta
        de apoyo para el análisis de catálogos y la evaluación A&amp;R.
      </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.caption("Modelo entrenado con Spotify Tracks Dataset (Kaggle). Las estimaciones reflejan patrones del dataset y no predicen directamente reproducciones futuras.")

st.markdown(
    f"""
    <div style="
        background-color: {GRIS_TARJETA};
        border: 1px solid {GRIS_ELEVADO};
        border-left: 4px solid {VERDE};
        border-radius: 10px;
        padding: 14px 18px;
        margin-bottom: 20px;
    ">
        <div style="display:flex; align-items:center; gap:9px; color:#FFFFFF; font-weight:600; font-size:0.95rem; margin-bottom:6px;">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" 
                 stroke="{VERDE_HOVER}" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" style="flex-shrink:0;">
                <path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"></path>
                <line x1="12" y1="9" x2="12" y2="13"></line>
                <line x1="12" y1="17" x2="12.01" y2="17"></line>
            </svg>
            <span>Uso responsable y criterio artístico</span>
        </div>
        <p style="margin:0; color:{GRIS_TEXTO}; font-size:0.9rem; line-height:1.5;">
            Este modelo es únicamente una herramienta de <strong>apoyo y referencia</strong> basada en patrones históricos 
            del Spotify Tracks Dataset, por lo que está sujeto a márgenes de error y sesgos de datos. 
            Sus resultados <strong>NO deben utilizarse como un ente decisivo</strong>: la sensibilidad humana, 
            el contexto cultural y el criterio artístico deben prevalecer <strong>siempre</strong> por sobre cualquier predicción algorítmica.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2 = st.tabs(["🎛️ Predicción individual", "📂 Predicción por lote"])

with tab1:
    st.subheader("Características de la pista")
    st.caption("Completa las características musicales y ejecuta el modelo para obtener una estimación.")

    with st.form("form_spotify"):
        st.markdown("#### 1. Información general")
        c1, c2, c3 = st.columns(3)
        with c1:
            track_genre = st.selectbox(
                "Género musical",
                options=lista_generos,
                index=lista_generos.index("pop") if "pop" in lista_generos else 0,
                help="Género asociado a la pista en el dataset.",
            )
        with c2:
            duration_min = st.number_input(
                "Duración (minutos)", min_value=0.1, max_value=30.0,
                value=3.55, step=0.05,
                help="Duración total de la pista en minutos.",
            )
        with c3:
            duration_category = st.selectbox(
                "Categoría de duración",
                options=["Corta", "Media", "Larga", "Muy larga"],
                index=1,
                help="Debe corresponder a los mismos intervalos categóricos utilizados al preparar el dataset de entrenamiento.",
            )

        st.markdown("#### 2. Características de audio")
        col1, col2, col3 = st.columns(3)
        with col1:
            danceability = st.slider("Danceability", 0.0, 1.0, 0.58, 0.01, help=DESCRIPCIONES["Danceability"])
            energy = st.slider("Energy", 0.0, 1.0, 0.68, 0.01, help=DESCRIPCIONES["Energy"])
            valence = st.slider("Valence", 0.0, 1.0, 0.46, 0.01, help=DESCRIPCIONES["Valence"])
            acousticness = st.slider("Acousticness", 0.0, 1.0, 0.17, 0.01, help=DESCRIPCIONES["Acousticness"])
        with col2:
            speechiness = st.slider("Speechiness", 0.0, 1.0, 0.05, 0.005, help=DESCRIPCIONES["Speechiness"])
            instrumentalness = st.slider("Instrumentalness", 0.0, 1.0, 0.0001, 0.0001, format="%.4f", help=DESCRIPCIONES["Instrumentalness"])
            liveness = st.slider("Liveness", 0.0, 1.0, 0.13, 0.01, help=DESCRIPCIONES["Liveness"])
            loudness = st.slider("Loudness (dB)", -40.0, 5.0, -7.0, 0.1, help=DESCRIPCIONES["Loudness"])
        with col3:
            tempo = st.number_input("Tempo (BPM)", min_value=30.0, max_value=250.0, value=122.0, step=0.5, help=DESCRIPCIONES["Tempo"])
            key = st.selectbox("Tonalidad", options=list(NOMBRES_TONALIDAD), format_func=lambda x: NOMBRES_TONALIDAD[x], index=5, help="Equivalencia interna Spotify: 0 = C, 1 = C♯, ..., 11 = B.")
            mode = st.selectbox("Modalidad", options=[1, 0], format_func=lambda x: "Mayor" if x == 1 else "Menor", help="Modo musical: mayor (1) o menor (0).")

        submit = st.form_submit_button("Predecir popularidad", type="primary", use_container_width=True)

    if submit:
        df_raw = pd.DataFrame([{
            "track_genre": track_genre,
            "duration_category": duration_category,
            "danceability": danceability,
            "energy": energy,
            "key": key,
            "loudness": loudness,
            "mode": mode,
            "speechiness": speechiness,
            "acousticness": acousticness,
            "instrumentalness": instrumentalness,
            "liveness": liveness,
            "valence": valence,
            "tempo": tempo,
            "duration_min": duration_min,
        }])
        try:
            X_proc = preparar_dataframe(df_raw, preprocesador)
            pred_num = int(modelo.predict(X_proc)[0])
            probs = modelo.predict_proba(X_proc)[0]
            clases = list(modelo.classes_)
            indice_ganador = int(probs.argmax())
            clase_ganadora = clases[indice_ganador]
            categoria = nombre_clase(pred_num)
            prob_ganadora = float(probs[indice_ganador])

            st.session_state["resultado_individual"] = {
                "categoria": categoria,
                "clase": pred_num,
                "probabilidad": prob_ganadora,
                "clases": clases,
                "probabilidades": probs.tolist(),
            }
        except Exception as error:
            st.error(f"No fue posible generar la predicción. Revisa los datos y los artefactos del modelo. Detalle: {error}")

    resultado = st.session_state.get("resultado_individual")
    if resultado:
        st.divider()
        st.subheader("Resultado de la evaluación")
        r1, r2, r3 = st.columns(3)
        with r1:
            st.metric("Popularidad estimada", resultado["categoria"])
        with r2:
            st.metric("Probabilidad de la clase ganadora", f"{resultado['probabilidad']:.1%}")
        with r3:
            st.metric("Clase predicha", str(resultado["clase"]) + " / 4")

        df_probs = pd.DataFrame({
            "Categoría": [nombre_clase(c) for c in resultado["clases"]],
            "Probabilidad": resultado["probabilidades"],
        }).sort_values("Probabilidad", ascending=False)
        left, right = st.columns([1.15, 1])
        with left:
            st.markdown("#### Distribución de probabilidades")
            st.bar_chart(df_probs.set_index("Categoría"), horizontal=True, color=VERDE)
            st.dataframe(
                df_probs.assign(**{"Probabilidad (%)": (df_probs["Probabilidad"] * 100).round(2)})[["Categoría", "Probabilidad (%)"]],
                hide_index=True,
                use_container_width=True,
            )
        with right:
            st.markdown("#### Análisis del potencial")
            st.markdown(
                f"<div style='background:#1A2420; border:1px solid #2B3932; border-left:4px solid {VERDE}; border-radius:10px; padding:16px;'>"
                f"<div style='color:{VERDE_HOVER}; font-weight:700; margin-bottom:8px;'>Lectura del modelo</div>"
                f"<div style='color:#E2EAE5; line-height:1.6;'>{interpretar_resultado(resultado['categoria'], resultado['probabilidad'])}</div>"
                "</div>",
                unsafe_allow_html=True,
            )
            st.caption("La probabilidad corresponde a la clase más probable según el modelo predictivo, no garantiza a una probabilidad de éxito comercial.")

@st.cache_data(show_spinner=False)
def procesar_lote_csv(contenido_bytes, _preprocesador, _modelo):
    df_lote = pd.read_csv(io.BytesIO(contenido_bytes))
    faltantes = [col for col in COLUMNAS_REQUERIDAS if col not in df_lote.columns]
    if faltantes:
        return None, None, "Faltan columnas obligatorias: " + ", ".join(faltantes)
    if df_lote.empty:
        return None, None, "El archivo CSV no contiene registros para predecir."

    df_lote = df_lote.copy()
    X_lote_proc = preparar_dataframe(df_lote, _preprocesador)
    predicciones = _modelo.predict(X_lote_proc)
    probabilidades = _modelo.predict_proba(X_lote_proc)
    clases_modelo = list(_modelo.classes_)
    probabilidades_ganadoras = probabilidades.max(axis=1)

    df_lote["Prediccion_Clase"] = predicciones.astype(int)
    df_lote["Prediccion_Popularidad"] = [nombre_clase(p) for p in predicciones]
    df_lote["Probabilidad_Clase_Predicha (%)"] = (
        probabilidades_ganadoras * 100
    ).round(2)
    for indice, clase in enumerate(clases_modelo):
        df_lote[f"Probabilidad_{nombre_clase(clase)} (%)"] = (
            probabilidades[:, indice] * 100
        ).round(2)

    conteo = pd.Series([nombre_clase(p) for p in predicciones]).value_counts()
    resumen = pd.DataFrame(
        {"Categoría": [nombre_clase(c) for c in clases_modelo]}
    )
    resumen["Cantidad"] = resumen["Categoría"].map(conteo).fillna(0).astype(int)
    resumen["Porcentaje (%)"] = (
        resumen["Cantidad"] / len(df_lote) * 100
    ).round(2)

    return df_lote, resumen, None


with tab2:
    st.subheader("Evaluación de un catálogo musical")
    st.write(
        "Carga un archivo CSV con las 14 variables predictoras. Puedes incluir columnas adicionales, como `artists`, `track_name` o `popularity`. Se conservarán en el archivo de salida."
    )
    st.info(
        "El archivo debe contener las columnas requeridas y utilizar las mismas categorías y codificaciones del dataset de entrenamiento.\n\n" \
        "Por ejemplo, en `duration_category`, se esperarán valores en español (Larga, Media, Corta) y no en inglés."
    )
    plantilla_csv = (
        pd.DataFrame(columns=COLUMNAS_REQUERIDAS)
        .to_csv(index=False)
        .encode("utf-8-sig")
    )
    st.download_button(
        "Descargar plantilla CSV de referencia",
        icon=":material/download:",
        data=plantilla_csv,
        file_name="plantilla_spotify.csv",
        mime="text/csv",
        key="descargar_plantilla",
    )

    with st.form("form_lote"):
        archivo_csv = st.file_uploader(
            "Selecciona tu archivo CSV",
            type=["csv"],
            key="csv_lote",
            help="Se recomienda utilizar un CSV con encabezados y codificación UTF-8.",
        )
        ejecutar_lote = st.form_submit_button(
            "Predecir lote",
            type="primary",
            use_container_width=True,
        )

    if ejecutar_lote:
        if archivo_csv is None:
            st.warning("Primero selecciona o arrastra un archivo CSV.")
        else:
            with st.spinner("Procesando catálogo y calculando predicciones..."):
                try:
                    datos, resumen, error_msg = procesar_lote_csv(
                        archivo_csv.getvalue(), preprocesador, modelo
                    )
                    if error_msg:
                        st.session_state.pop("resultado_lote", None)
                        st.error(error_msg)
                    else:
                        st.session_state["resultado_lote"] = {
                            "datos": datos,
                            "resumen": resumen,
                            "id_archivo": (archivo_csv.name, archivo_csv.size),
                        }
                except Exception as error:
                    st.session_state.pop("resultado_lote", None)
                    st.error(f"Ocurrió un error al procesar el archivo: {error}")

    resultado_lote = st.session_state.get("resultado_lote")
    if resultado_lote:
        datos = resultado_lote["datos"]
        resumen = resultado_lote["resumen"]
        st.divider()
        st.subheader("Resumen del análisis")
        total = len(datos)
        promedio_prob = datos["Probabilidad_Clase_Predicha (%)"].mean()
        m1, m2, m3 = st.columns(3)
        m1.metric("Canciones procesadas", f"{total:,}")
        m2.metric(
            "Categoría más frecuente",
            str(resumen.loc[resumen["Cantidad"].idxmax(), "Categoría"]),
        )
        m3.metric(
            "Probabilidad media de clase ganadora", f"{promedio_prob:.1f}%"
        )

        st.markdown("#### Distribución de popularidad estimada")
        c1, c2 = st.columns([1.1, 1])
        with c1:
            st.bar_chart(resumen.set_index("Categoría")[["Cantidad"]], color=VERDE)
        with c2:
            st.dataframe(resumen, hide_index=True, use_container_width=True)

        st.markdown("#### Detalle de predicciones")
        st.caption(
            "Se muestran hasta 100 registros en pantalla. El archivo descargable incluye todos los registros y las probabilidades de cada categoría."
        )
        st.dataframe(datos.head(100), use_container_width=True, hide_index=True)

        csv_out = datos.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            label="Descargar CSV con predicciones",
            icon=":material/download:",
            data=csv_out,
            file_name="spotify_predicciones.csv",
            mime="text/csv",
            type="primary",
            use_container_width=True,
            key="descargar_predicciones",
        )

st.divider()
st.markdown(
    f"""
    <div style="text-align: center; color: {GRIS_TEXTO}; font-size: 0.82rem; padding: 8px 0 20px 0;">
        <strong>Spotify Track Analyzer</strong> · MLY1101 · SCY1102 · Modelo entrenado con fines exploratorios y de apoyo.<br>
        <u>La música es una expresión humana: ninguna máquina reemplaza la intuición creativa ni el juicio artístico.</u>
    </div>
    """,
    unsafe_allow_html=True,
)