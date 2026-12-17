
import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
import plotly.graph_objects as go

# =========================================================
# 1. CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Breast Cancer AI",
    page_icon="🎗️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# 2. IDENTITE VISUELLE
# =========================================================

st.markdown("""
<style>

/* Fond général */
.stApp {
    background-color: #FFF4F7;
    color: #593746;
}

/* Zone principale */
[data-testid="stMainBlockContainer"] {
    padding: 2rem 3rem 3rem 3rem;
}

/* Barre latérale */
[data-testid="stSidebar"] {
    background-color: #F9E2EA;
    border-right: 1px solid #F0CBD8;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #8E4563;
}

/* Titres */
h1, h2, h3, h4 {
    color: #8E4563 !important;
}

/* Bannière */
.header-banner {
    background: linear-gradient(120deg, #F9E2EA, #FFF9FB);
    border: 1px solid #F0CBD8;
    border-radius: 18px;
    padding: 28px;
    margin-bottom: 25px;
}

.header-title {
    font-size: 32px;
    font-weight: 800;
    color: #8E4563;
}

.header-subtitle {
    color: #956D7D;
    font-size: 15px;
    margin-top: 8px;
}

/* Cartes métriques */
div[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #F0CBD8;
    border-radius: 14px;
    padding: 18px;
    box-shadow: 0 3px 12px rgba(142,69,99,0.05);
}

/* Cartes personnalisées */
.info-card {
    background: #FFFFFF;
    border: 1px solid #F0CBD8;
    border-left: 5px solid #D88AA6;
    border-radius: 13px;
    padding: 20px;
    margin-bottom: 15px;
    color: #593746;
}

/* Formulaires */
[data-testid="stForm"] {
    background: #FFFAFB;
    border: 1px solid #F0CBD8;
    border-radius: 14px;
    padding: 22px;
}

/* Champs de saisie */
div[data-baseweb="input"] {
    background: #FFFFFF;
    border-radius: 8px;
}

div[data-baseweb="input"] input {
    color: #593746;
}

/* Boutons */
div.stButton > button,
div.stFormSubmitButton > button {
    background-color: #B96887;
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 600;
    padding: 11px 20px;
    transition: 0.2s;
}

div.stButton > button:hover,
div.stFormSubmitButton > button:hover {
    background-color: #8E4563;
    color: white;
    border: none;
}

/* Séparateurs */
hr {
    border-color: #EBCBD7;
}

/* Messages */
div[data-testid="stAlert"] {
    border-radius: 11px;
}

/* Pied de page */
footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. VARIABLES DU DATASET
# =========================================================

features_mean = [
    "radius_mean", "texture_mean", "perimeter_mean",
    "area_mean", "smoothness_mean", "compactness_mean",
    "concavity_mean", "concave points_mean",
    "symmetry_mean", "fractal_dimension_mean"
]

features_se = [
    "radius_se", "texture_se", "perimeter_se",
    "area_se", "smoothness_se", "compactness_se",
    "concavity_se", "concave points_se",
    "symmetry_se", "fractal_dimension_se"
]

features_worst = [
    "radius_worst", "texture_worst", "perimeter_worst",
    "area_worst", "smoothness_worst", "compactness_worst",
    "concavity_worst", "concave points_worst",
    "symmetry_worst", "fractal_dimension_worst"
]

features = features_mean + features_se + features_worst


# =========================================================
# 4. CHARGEMENT DU MODELE ET DU SCALER
# =========================================================

@st.cache_resource
def charger_modele():

    modele = tf.keras.models.load_model(
        "models/ann2_cancer.keras"
    )

    scaler = joblib.load(
        "models/robust_scaler.pkl"
    )

    return modele, scaler


if not os.path.exists("models/ann2_cancer.keras"):
    st.error("Le modèle ANN_2 est introuvable.")
    st.stop()

if not os.path.exists("models/robust_scaler.pkl"):
    st.error("Le fichier RobustScaler est introuvable.")
    st.stop()

try:
    modele, scaler = charger_modele()

except Exception as erreur:
    st.error(f"Erreur de chargement : {erreur}")
    st.stop()


# Vérification de la compatibilité
if modele.input_shape[-1] != len(features):
    st.error("Le nombre de variables ne correspond pas au modèle.")
    st.stop()

if hasattr(scaler, "feature_names_in_"):
    if list(scaler.feature_names_in_) != features:
        st.error("L'ordre des variables du scaler est incorrect.")
        st.stop()


# =========================================================
# 5. BARRE LATERALE
# =========================================================

with st.sidebar:

    st.markdown(
        "<h2 style='text-align:center;'>🎗️ Breast Cancer AI</h2>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<p style='text-align:center;color:#956D7D;'>"
        "Intelligence artificielle & santé</p>",
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown("### NAVIGATION")

    page = st.radio(
        "Choisir une page",
        [
            "Tableau de bord",
            "Nouvelle prédiction",
            "À propos"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("### INFORMATIONS DU MODÈLE")

    st.success("ANN_2 opérationnel")

    st.write("**Architecture :** 30 → 32 → 16 → 1")
    st.write("**Framework :** TensorFlow 2.15.1")
    st.write("**Prétraitement :** RobustScaler")
    st.write("**Variables :** 30")
    st.write("**Classes :** 2")

    st.divider()

    st.markdown(
        "<p style='font-size:12px;color:#956D7D;'>"
        "Projet académique<br>"
        "Intelligence Artificielle & Big Data"
        "</p>",
        unsafe_allow_html=True
    )


# =========================================================
# 6. BANNIERE PRINCIPALE
# =========================================================

st.markdown("""
<div class="header-banner">
    <div class="header-title">
        🎗️ Breast Cancer AI
    </div>
    <div class="header-subtitle">
        Plateforme intelligente de classification du cancer du sein
        basée sur un réseau de neurones artificiels.
    </div>
</div>
""", unsafe_allow_html=True)


# =========================================================
# 7. PAGE TABLEAU DE BORD
# =========================================================

if page == "Tableau de bord":

    st.markdown("## Tableau de bord")

    st.write(
        "Bienvenue sur notre plateforme expérimentale "
        "de classification basée sur l'intelligence artificielle."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Modèle utilisé", "ANN_2")

    with col2:
        st.metric("Variables d'entrée", "30")

    with col3:
        st.metric("Classes de sortie", "2")

    st.markdown("### Présentation du système")

    st.markdown("""
    <div class="info-card">
        <h3>Objectif du projet</h3>
        Développer un modèle de classification à base de réseau
        de neurones artificiels capable d'analyser les caractéristiques
        numériques du dataset Breast Cancer Wisconsin Diagnostic.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Les classes étudiées")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="info-card">
            <h3 style="color:#287A61 !important;">Classe 0 — Bénin</h3>
            Classification correspondant à la catégorie B du dataset.
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="info-card">
            <h3 style="color:#B96887 !important;">Classe 1 — Malin</h3>
            Classification correspondant à la catégorie M du dataset.
        </div>
        """, unsafe_allow_html=True)

    st.info(
        "Pour commencer, sélectionnez « Nouvelle prédiction » "
        "dans le menu de navigation."
    )


# =========================================================
# 8. PAGE NOUVELLE PREDICTION
# =========================================================

elif page == "Nouvelle prédiction":

    st.markdown("## Nouvelle prédiction")

    st.write(
        "Veuillez renseigner les 30 caractéristiques numériques "
        "issues des mesures disponibles."
    )

    st.warning(
        "Les valeurs doivent provenir de mesures réelles. "
        "Ne renseignez pas de valeurs inventées."
    )

    valeurs = {}

    with st.form("formulaire_prediction"):

        # MEAN
        st.markdown("### 01 — Caractéristiques moyennes (Mean)")

        st.caption(
            "Mesures moyennes des caractéristiques de la tumeur."
        )

        colonnes = st.columns(2)

        for i, feature in enumerate(features_mean):

            with colonnes[i % 2]:

                valeurs[feature] = st.number_input(
                    feature,
                    min_value=0.0,
                    value=0.0,
                    format="%.6f",
                    key=feature
                )

        st.divider()

        # SE
        st.markdown("### 02 — Erreurs standards (SE)")

        st.caption(
            "Mesures de dispersion ou d'incertitude des caractéristiques."
        )

        colonnes = st.columns(2)

        for i, feature in enumerate(features_se):

            with colonnes[i % 2]:

                valeurs[feature] = st.number_input(
                    feature,
                    min_value=0.0,
                    value=0.0,
                    format="%.6f",
                    key=feature
                )

        st.divider()

        # WORST
        st.markdown("### 03 — Caractéristiques extrêmes (Worst)")

        st.caption(
            "Valeurs les plus élevées observées pour chaque caractéristique."
        )

        colonnes = st.columns(2)

        for i, feature in enumerate(features_worst):

            with colonnes[i % 2]:

                valeurs[feature] = st.number_input(
                    feature,
                    min_value=0.0,
                    value=0.0,
                    format="%.6f",
                    key=feature
                )

        st.divider()

        lancer = st.form_submit_button(
            "🔍 Effectuer la classification",
            use_container_width=True
        )


    # =====================================================
    # 9. RESULTATS DE LA PREDICTION
    # =====================================================

    if lancer:

        donnees = pd.DataFrame(
            [[valeurs[f] for f in features]],
            columns=features
        )

        # Transformation des données
        donnees_scaled = scaler.transform(donnees)

        # Prédiction
        probabilite_malin = float(
            modele.predict(
                donnees_scaled,
                verbose=0
            )[0][0]
        )

        probabilite_malin = float(
            np.clip(probabilite_malin, 0, 1)
        )

        probabilite_benin = 1 - probabilite_malin

        prediction = (
            1 if probabilite_malin >= 0.5 else 0
        )

        st.divider()

        st.markdown("## Résultat de la classification")

        if prediction == 0:

            st.success("Résultat du modèle : BÉNIN")

        else:

            st.error("Résultat du modèle : MALIN")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Probabilité estimée — Bénin",
                f"{probabilite_benin * 100:.2f}%"
            )

        with col2:
            st.metric(
                "Probabilité estimée — Malin",
                f"{probabilite_malin * 100:.2f}%"
            )

        # Graphique Plotly
        fig = go.Figure()

        fig.add_trace(
            go.Bar(
                x=["Bénin", "Malin"],
                y=[
                    probabilite_benin * 100,
                    probabilite_malin * 100
                ],
                text=[
                    f"{probabilite_benin * 100:.2f}%",
                    f"{probabilite_malin * 100:.2f}%"
                ],
                textposition="auto",
                marker=dict(
                    color=["#91BDAE", "#D88AA6"]
                )
            )
        )

        fig.update_layout(
            title="Répartition des probabilités estimées",
            yaxis_title="Pourcentage",
            yaxis_range=[0, 100],
            template="plotly_white",
            showlegend=False,
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            font=dict(color="#593746"),
            margin=dict(l=20, r=20, t=60, b=20)
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        # Rapport téléchargeable
        rapport = donnees.copy()

        rapport["Prediction"] = (
            "Malin" if prediction == 1 else "Bénin"
        )

        rapport["Probabilite_benin"] = probabilite_benin
        rapport["Probabilite_malin"] = probabilite_malin

        st.download_button(
            "📥 Télécharger le rapport CSV",
            data=rapport.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="resultat_classification.csv",
            mime="text/csv"
        )

        st.info(
            "Les résultats sont des prédictions expérimentales du modèle. "
            "Ils ne constituent pas un diagnostic médical."
        )


# =========================================================
# 10. PAGE A PROPOS
# =========================================================

elif page == "À propos":

    st.markdown("## À propos du projet")

    st.markdown("""
    <div class="info-card">
        <h3>Breast Cancer AI</h3>
        Cette plateforme a été développée dans le cadre d'un projet
        académique en Intelligence Artificielle et Big Data.
        Elle utilise un réseau de neurones artificiels pour étudier
        la classification des observations du dataset Breast Cancer
        Wisconsin Diagnostic.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Technologies utilisées")

    technologies = pd.DataFrame({
        "Technologie": [
            "Python",
            "TensorFlow / Keras",
            "Scikit-learn",
            "Streamlit",
            "Plotly",
            "Pandas / NumPy"
        ],
        "Utilisation": [
            "Langage de programmation",
            "Construction du réseau ANN",
            "Prétraitement et évaluation",
            "Interface web",
            "Visualisation graphique",
            "Manipulation des données"
        ]
    })

    st.dataframe(
        technologies,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### Modèle retenu")

    st.markdown("""
    - Architecture : 30 → 32 → 16 → 1
    - Fonction d'activation cachée : ReLU
    - Fonction de sortie : Sigmoid
    - Optimiseur : Adam
    - Fonction de perte : Binary Crossentropy
    - Normalisation : RobustScaler
    """)

    st.warning(
        "Cette application est un prototype académique. "
        "Elle ne remplace pas l'avis d'un professionnel de santé "
        "et ne doit pas être utilisée pour établir un diagnostic médical."
    )


# =========================================================
# 11. PIED DE PAGE
# =========================================================

st.divider()

st.markdown(
    """
    <div style="
        text-align:center;
        color:#956D7D;
        font-size:12px;
        padding:10px;
    ">
        🎗️ Breast Cancer AI |
        Projet académique en Intelligence Artificielle & Big Data
    </div>
    """,
    unsafe_allow_html=True
)
