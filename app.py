import streamlit as st
import pandas as pd
import joblib

from pathlib import Path


# Configuration de la page
st.set_page_config(
    page_title="SportWell AI",
    page_icon="🏃",
    layout="wide"
)


# Chemin du modèle
BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR
    / "model"
    / "sportwell_pipeline.joblib"
)


# Chargement du modèle
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


if not MODEL_PATH.exists():
    st.error("Le modèle est introuvable.")
    st.stop()


artifact = load_model()

model = artifact["pipeline"]

categories = artifact["categories"]

metrics = artifact["metrics"]


# En-tête
st.title("🏃 SportWell AI")

st.subheader(
    "Prédiction du bien-être des étudiants"
)

st.write(
    "Estimation du bien-être général à partir "
    "des caractéristiques et de la pratique "
    "sportive des étudiants."
)

st.divider()


# Informations sur le modèle
st.sidebar.title("SportWell AI")

st.sidebar.write(
    "Master Transformation Digitale "
    "et Technologies du Sport"
)

st.sidebar.write("I2S Settat")

st.sidebar.write("Auteur : Said Ouchrif")

st.sidebar.divider()

st.sidebar.write("Modèle sélectionné")

st.sidebar.success(artifact["model_name"])

st.sidebar.metric(
    "MAE Test",
    f"{metrics['MAE']:.2f}"
)

st.sidebar.metric(
    "RMSE Test",
    f"{metrics['RMSE']:.2f}"
)

st.sidebar.metric(
    "R² Test",
    f"{metrics['R2']:.2f}"
)


# Formulaire
st.header("Profil de l'étudiant")

with st.form("prediction_form"):

    col1, col2 = st.columns(2)

    with col1:

        age = st.number_input(
            "Âge",
            min_value=artifact["age_min"],
            max_value=artifact["age_max"],
            value=artifact["age_min"],
            step=1
        )

        sexe = st.selectbox(
            "Sexe",
            categories["Sexe"]
        )

        nombre_seances = st.number_input(
            "Nombre de séances sportives",
            min_value=artifact["sessions_min"],
            max_value=artifact["sessions_max"],
            value=artifact["sessions_min"],
            step=1
        )

    with col2:

        type_activite = st.selectbox(
            "Type d'activité sportive",
            categories["Type_activite"]
        )

        satisfaction_order = [
            "Très insatisfait(e)",
            "Insatisfait(e)",
            "Neutre",
            "Satisfait(e)",
            "Très satisfait(e)"
        ]

        available_satisfaction = [
            level
            for level in satisfaction_order
            if level in categories[
                "Satisfaction_equipements"
            ]
        ]

        satisfaction = st.selectbox(
            "Satisfaction des équipements",
            available_satisfaction
        )

    submitted = st.form_submit_button(
        "Estimer le bien-être",
        use_container_width=True,
        type="primary"
    )


# Prédiction
if submitted:

    input_data = pd.DataFrame([{
        "Age": age,
        "Sexe": sexe,
        "Nombre_seances": nombre_seances,
        "Type_activite": type_activite,
        "Satisfaction_equipements": satisfaction
    }])

    prediction = float(
        model.predict(input_data)[0]
    )

    st.divider()

    st.header("Résultat de la prédiction")

    st.metric(
        "Score de bien-être estimé",
        f"{prediction:.2f} / 100"
    )

    if 0 <= prediction <= 100:

        st.progress(prediction / 100)

    else:

        st.warning(
            "La prédiction est hors de l'intervalle "
            "théorique de 0 à 100. Elle doit être "
            "interprétée avec prudence."
        )

    if artifact["model_name"] == "Dummy Regressor":

        st.info(
            "Le modèle sélectionné prédit une moyenne "
            "et ne fournit pas une estimation personnalisée."
        )

    elif metrics["MAE"] >= metrics["baseline_MAE"]:

        st.warning(
            "Le modèle n'a pas démontré d'amélioration "
            "par rapport à la baseline sur le jeu de test."
        )


# Limites
st.divider()

st.info(
    "Prototype universitaire entraîné sur un petit "
    "échantillon. Les résultats sont indicatifs et "
    "ne constituent pas un diagnostic médical."
)

st.caption(
    "SportWell AI | Said Ouchrif | I2S Settat"
)