import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Predictor de Popularidad - Spotify", page_icon="🎵", layout="wide"
)

MAPEO_INVERSO = {
    0: "Muy baja",
    1: "Baja",
    2: "Media",
    3: "Alta",
    4: "Muy alta",
}

COLUMNAS_REQUERIDAS = [
    "track_genre",
    "duration_category",
    "danceability",
    "energy",
    "key",
    "loudness",
    "mode",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
    "duration_min",
]


@st.cache_resource
def cargar_artefactos():
    preprocesador = joblib.load("outputs/preprocesador_spotify.pkl")
    modelo = joblib.load("outputs/modelo_lightgbm_optimizado.pkl")
    return preprocesador, modelo


@st.cache_data
def cargar_generos():
    df_ref = pd.read_csv("dataset/spotify_engineering.csv", usecols=["track_genre"])
    return sorted(df_ref["track_genre"].dropna().unique().tolist())


try:
    preprocesador, modelo = cargar_artefactos()
    lista_generos = cargar_generos()
except FileNotFoundError as e:
    st.error(f"Error al cargar archivos necesarios: {e}")
    st.stop()

st.title("🎵 Predictor de Popularidad de Canciones (Spotify)")
st.markdown(
    "Ingresa las características musicales de una pista para predecir su categoría de popularidad."
)

tab1, tab2 = st.tabs(["🎛️ Predicción Individual", "📂 Predicción por Lote (CSV)"])

with tab1:
    with st.form("form_spotify"):
        st.subheader("1. Categorías y Duración")
        c1, c2, c3 = st.columns(3)
        with c1:
            track_genre = st.selectbox(
                "Género Musical (track_genre)",
                options=lista_generos,
                index=lista_generos.index("pop") if "pop" in lista_generos else 0,
            )
        with c2:
            duration_min = st.number_input(
                "Duración en minutos (duration_min)",
                min_value=0.1,
                max_value=30.0,
                value=3.55,
                step=0.05,
            )
        with c3:
            # Sugerir automáticamente la categoría según duration_min, pero permitir ajustarla
            duration_category = st.selectbox(
                "Categoría de Duración (duration_category)",
                options=["Corta", "Media", "Larga", "Muy larga"],
                index=1,
            )

        st.subheader("2. Características de Audio")
        col1, col2, col3 = st.columns(3)

        with col1:
            danceability = st.slider("Danceability (Bailabilidad)", 0.0, 1.0, 0.58, 0.01)
            energy = st.slider("Energy (Energía)", 0.0, 1.0, 0.68, 0.01)
            valence = st.slider("Valence (Positividad musical)", 0.0, 1.0, 0.46, 0.01)
            acousticness = st.slider(
                "Acousticness (Acústica)", 0.0, 1.0, 0.17, 0.01
            )

        with col2:
            speechiness = st.slider(
                "Speechiness (Presencia de voz)", 0.0, 1.0, 0.05, 0.005
            )
            instrumentalness = st.slider(
                "Instrumentalness (Instrumentalidad)",
                0.0,
                1.0,
                0.0001,
                0.001,
                format="%.4f",
            )
            liveness = st.slider(
                "Liveness (Probabilidad en vivo)", 0.0, 1.0, 0.13, 0.01
            )
            loudness = st.slider(
                "Loudness (Volumen en dB)", -40.0, 5.0, -7.0, 0.1
            )

        with col3:
            tempo = st.number_input(
                "Tempo (BPM)", min_value=30.0, max_value=250.0, value=122.0, step=0.5
            )
            key = st.selectbox(
                "Tonalidad (key: 0=C, 1=C#, ..., 11=B)",
                options=list(range(12)),
                index=5,
            )
            mode = st.selectbox(
                "Modalidad (mode)",
                options=[1, 0],
                format_func=lambda x: "1 (Mayor)" if x == 1 else "0 (Menor)",
            )

        submit = st.form_submit_button("Predecir Popularidad", type="primary")

    if submit:
        # Construir DataFrame con los nombres originales exactos
        df_raw = pd.DataFrame(
            [
                {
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
                }
            ]
        )

        # 1. Transformar usando el pipeline entrenado
        X_proc = preprocesador.transform(df_raw)
        df_proc = pd.DataFrame(
            X_proc, columns=preprocesador.get_feature_names_out()
        )

        # 2. Predecir con LightGBM
        pred_num = int(modelo.predict(df_proc)[0])
        pred_texto = MAPEO_INVERSO.get(pred_num, str(pred_num))
        probs = modelo.predict_proba(df_proc)[0]

        st.divider()
        res1, res2 = st.columns([1, 2])

        with res1:
            st.metric(
                label="Popularidad Predicha",
                value=pred_texto,
                delta=f"Clase {pred_num}",
            )

        with res2:
            st.write("**Distribución de Probabilidades:**")
            df_probs = pd.DataFrame(
                {
                    "Categoría": [MAPEO_INVERSO[c] for c in modelo.classes_],
                    "Probabilidad (%)": [round(p * 100, 2) for p in probs],
                }
            )
            st.bar_chart(df_probs.set_index("Categoría"))

with tab2:
    st.subheader("Subir dataset sin preprocesar (ej. formato spotify_engineering.csv)")
    st.info(
        "El CSV puede incluir columnas extra como `artists`, `track_name` o `popularity`; la aplicación seleccionará y transformará automáticamente las 14 variables predictoras."
    )

    archivo_csv = st.file_uploader("Selecciona tu archivo CSV", type=["csv"])

    if archivo_csv is not None:
        df_lote = pd.read_csv(archivo_csv)
        faltantes = [c for c in COLUMNAS_REQUERIDAS if c not in df_lote.columns]

        if faltantes:
            st.error(f"Faltan columnas obligatorias en el CSV: {faltantes}")
        else:
            X_lote_proc = preprocesador.transform(df_lote[COLUMNAS_REQUERIDAS])
            df_lote_proc = pd.DataFrame(
                X_lote_proc, columns=preprocesador.get_feature_names_out()
            )

            preds_num = modelo.predict(df_lote_proc)
            df_lote["Prediccion_Clase"] = preds_num
            df_lote["Prediccion_Popularidad"] = [
                MAPEO_INVERSO[int(p)] for p in preds_num
            ]

            st.success(f"Se procesaron {len(df_lote)} canciones correctamente.")
            st.dataframe(df_lote.head(20), use_container_width=True)

            csv_out = df_lote.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="⬇️ Descargar CSV con Predicciones",
                data=csv_out,
                file_name="spotify_predicciones.csv",
                mime="text/csv",
            )