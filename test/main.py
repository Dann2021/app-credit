import streamlit as st
from traitement import (
    convert_dataset,
    get_variable_descriptions,
    preparer_donnees,
    statistiques_descriptives,
    entrainer_modele,
    resultats_statsmodels,
    evaluer_modele,
    verifier_hypotheses,
    graphique_distribution_Y,
    graphique_histogrammes,
    graphique_correlation,
    graphique_coefficients,
    graphique_odds_ratios,
    graphique_confusion,
    graphique_roc,
)

# Application principale
st.set_page_config(page_title="Credit Risk Analysis", layout="wide")

# title
st.title("📊 credit-app", text_alignment="left")
st.text(
    "Application de prédiction du risque de crédit conçue pour un mémoire de fin d'études"
)

# sidebar
st.sidebar.badge("version 1.0")
st.sidebar.header("📋 Navigation")

# Main navigation
page = st.sidebar.radio(
    "Sélectionner une section:",
    ["Données", "Analyse Descriptive", "Modélisation", "Résultats & Validation"],
)

# Uploader dans la sidebar
data_st = st.sidebar.file_uploader("Charger la base de données", type="xlsx")

if not data_st:
    st.warning("⚠️ Veuillez charger un fichier Excel pour commencer")
    st.info("Dimensions attendues: données bancaires gabonaises (Code commence par 400)")
    st.stop()

# Charger les données
dataset = convert_dataset(dataset=data_st)

# ============================================
# PAGE 1 : DONNÉES
# ============================================
if page == "Données":
    st.header("🗂️ Données Chargées")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Banques", len(dataset))
    with col2:
        st.metric("Observations", len(dataset))
    with col3:
        st.metric("Variables", len(dataset.columns))

    st.subheader("Dataset complet")
    st.dataframe(dataset, use_container_width=True)

    st.subheader("📖 Tableau de correspondances des variables")
    df_desc = get_variable_descriptions()
    st.dataframe(df_desc, use_container_width=True)

    # Download button
    csv = dataset.to_csv(index=False)
    st.download_button(
        label="Télécharger les données en CSV",
        data=csv,
        file_name="gabon_data.csv",
        mime="text/csv",
    )

# ============================================
# PAGE 2 : ANALYSE DESCRIPTIVE
# ============================================
elif page == "Analyse Descriptive":
    st.header("📈 Analyse Descriptive")

    # Préparer les données (pour avoir la variable Y)
    donnees = preparer_donnees(data_st)
    gabon = donnees["gabon"]

    # Statistiques descriptives
    st.subheader("Statistiques Descriptives")
    stats = statistiques_descriptives(gabon)
    st.dataframe(stats, use_container_width=True)

    # Graphiques
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Distribution de Y (Variable dépendante)")
        fig_y = graphique_distribution_Y(gabon)
        st.pyplot(fig_y)

    with col2:
        st.subheader("Corrélation entre variables")
        fig_corr = graphique_correlation(gabon)
        st.pyplot(fig_corr)

    st.subheader("Distribution des variables explicatives")
    fig_hist = graphique_histogrammes(gabon)
    st.pyplot(fig_hist)

# ============================================
# PAGE 3 : MODÉLISATION
# ============================================
elif page == "Modélisation":
    st.header("🤖 Modélisation Logistique")

    # Préparer les données
    donnees = preparer_donnees(data_st)
    X_train = donnees["X_train"]
    X_test = donnees["X_test"]
    Y_train = donnees["Y_train"]
    Y_test = donnees["Y_test"]
    X = donnees["X"]
    Y = donnees["Y"]

    st.info("📊 Modèle: Régression Logistique Binaire")
    st.text("Variables explicatives: CAR, ROA, Taill, Tang, Spread, TPIB")

    # Entraîner le modèle
    model = entrainer_modele(X_train, Y_train)

    # Résultats Statsmodels
    resultats_df, result = resultats_statsmodels(X, Y)

    st.subheader("Coefficients et Significativité")
    st.dataframe(resultats_df, use_container_width=True)

    # Graphiques des coefficients
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Coefficients β")
        fig_coef = graphique_coefficients(resultats_df)
        st.pyplot(fig_coef)

    with col2:
        st.subheader("Odds Ratios (exp(β))")
        fig_or = graphique_odds_ratios(resultats_df)
        st.pyplot(fig_or)

    # Summary statistiques
    with st.expander("📋 Résumé Complet du Modèle"):
        st.text(str(result.summary()))

# ============================================
# PAGE 4 : RÉSULTATS & VALIDATION
# ============================================
elif page == "Résultats & Validation":
    st.header("✅ Résultats et Validation du Modèle")

    # Préparer les données
    donnees = preparer_donnees(data_st)
    X_train = donnees["X_train"]
    X_test = donnees["X_test"]
    Y_train = donnees["Y_train"]
    Y_test = donnees["Y_test"]
    X = donnees["X"]
    Y = donnees["Y"]
    X_bancaires = donnees["X_bancaires"]
    X_macro = donnees["X_macro"]

    # Entraîner et évaluer
    model = entrainer_modele(X_train, Y_train)
    resultats_df, _ = resultats_statsmodels(X, Y)
    performance = evaluer_modele(model, X_test, Y_test)

    # Métriques principales
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Accuracy", f"{performance['accuracy']:.2%}")
    with col2:
        st.metric("Precision", f"{performance['precision']:.2%}")
    with col3:
        st.metric("Recall", f"{performance['recall']:.2%}")
    with col4:
        st.metric("F1-Score", f"{performance['f1']:.2%}")

    # AUC
    st.metric("AUC-ROC", f"{performance['auc']:.3f}")

    # Graphiques de validation
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Matrice de Confusion")
        fig_cm = graphique_confusion(performance["confusion_matrix"])
        st.pyplot(fig_cm)

    with col2:
        st.subheader("Courbe ROC")
        fig_roc = graphique_roc(
            performance["fpr"], performance["tpr"], performance["auc"]
        )
        st.pyplot(fig_roc)

    # Vérification des hypothèses
    st.subheader("🎯 Vérification des Hypothèses")
    hypotheses = verifier_hypotheses(resultats_df, X_bancaires, X_macro)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("H1 - Facteurs Bancaires")
        if hypotheses["h1_verifiee"]:
            st.success("✅ H1 Vérifiée")
        else:
            st.error("❌ H1 Non Vérifiée")
        st.write("**Variables significatives:**")
        if len(hypotheses["h1_significatives"]) > 0:
            st.dataframe(
                hypotheses["h1_significatives"][["Variable", "Coefficient (β)", "P-value"]],
                use_container_width=True,
            )
        else:
            st.write("Aucune variable bancaire n'est significative")

    with col2:
        st.subheader("H2 - Facteurs Macroéconomiques")
        if hypotheses["h2_verifiee"]:
            st.success("✅ H2 Vérifiée")
        else:
            st.error("❌ H2 Non Vérifiée")
        st.write("**Variables significatives:**")
        if len(hypotheses["h2_significatives"]) > 0:
            st.dataframe(
                hypotheses["h2_significatives"][["Variable", "Coefficient (β)", "P-value"]],
                use_container_width=True,
            )
        else:
            st.write("Aucune variable macroéconomique n'est significative")
