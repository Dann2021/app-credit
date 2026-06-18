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

st.set_page_config(page_title="Credit Risk Analysis", layout="wide")

st.markdown(
    """
<style>
.block-container{
    padding-top:1rem;
    padding-bottom:1rem;
    max-width:95%;
}

h1{
    margin-bottom:0.2rem;
}

div[data-testid="stMetric"]{
    text-align:center;
}
</style>
""",
    unsafe_allow_html=True,
)

st.title("📊 Credit Risk Analysis")
st.caption("Application de prédiction du risque de crédit bancaire")

st.sidebar.badge("Version 1.0")
data_st = st.sidebar.file_uploader("Charger la base de données", type=["xlsx"])

page = st.segmented_control(
    "Navigation",
    ["Données", "Analyse", "Modélisation", "Validation"],
    default="Données",
)

if not data_st:
    st.warning("⚠️ Veuillez charger un fichier Excel pour commencer")
    st.info(
        "Dimensions attendues : données bancaires gabonaises (Code commence par 400)"
    )
    st.stop()

dataset = convert_dataset(dataset=data_st)

if page == "Données":

    st.header("🗂️ Données Chargées")

    with st.container(border=True):

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Banques", len(dataset))

        with col2:
            st.metric("Observations", len(dataset))

        with col3:
            st.metric("Variables", len(dataset.columns))

    tab1, tab2 = st.tabs(["📄 Dataset", "📖 Dictionnaire"])

    with tab1:

        st.dataframe(dataset.head(20), use_container_width=True, height=350)

        with st.expander("Voir l'ensemble du dataset"):
            st.dataframe(dataset, use_container_width=True, height=500)

        csv = dataset.to_csv(index=False)

        st.download_button(
            label="Télécharger les données en CSV",
            data=csv,
            file_name="gabon_data.csv",
            mime="text/csv",
        )

    with tab2:

        df_desc = get_variable_descriptions()

        st.dataframe(df_desc, use_container_width=True, height=400)

elif page == "Analyse":

    st.header("📈 Analyse Descriptive")

    donnees = preparer_donnees(data_st)
    gabon = donnees["gabon"]

    stats = statistiques_descriptives(gabon)

    tab_stats, tab_graphs = st.tabs(["📊 Statistiques", "📈 Visualisations"])

    with tab_stats:

        st.dataframe(stats, use_container_width=True, height=400)

    with tab_graphs:

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Distribution de Y")
            st.pyplot(graphique_distribution_Y(gabon))

        with col2:
            st.subheader("Corrélations")
            st.pyplot(graphique_correlation(gabon))

        with st.expander("Histogrammes des variables explicatives"):
            st.pyplot(graphique_histogrammes(gabon))

elif page == "Modélisation":

    st.header("🤖 Modélisation Logistique")

    donnees = preparer_donnees(data_st)

    X_train = donnees["X_train"]
    Y_train = donnees["Y_train"]
    X = donnees["X"]
    Y = donnees["Y"]

    st.info("📊 Régression Logistique Binaire")

    model = entrainer_modele(X_train, Y_train)

    resultats_df, result = resultats_statsmodels(X, Y)

    tab1, tab2, tab3 = st.tabs(["📋 Coefficients", "📈 Visualisations", "📄 Résumé"])

    with tab1:

        st.dataframe(resultats_df, use_container_width=True, height=400)

    with tab2:

        col1, col2 = st.columns(2)

        with col1:
            st.pyplot(graphique_coefficients(resultats_df))

        with col2:
            st.pyplot(graphique_odds_ratios(resultats_df))

    with tab3:

        st.text(str(result.summary()))

elif page == "Validation":

    st.header("✅ Résultats et Validation")

    donnees = preparer_donnees(data_st)

    X_train = donnees["X_train"]
    X_test = donnees["X_test"]
    Y_train = donnees["Y_train"]
    Y_test = donnees["Y_test"]
    X = donnees["X"]
    Y = donnees["Y"]
    X_bancaires = donnees["X_bancaires"]
    X_macro = donnees["X_macro"]

    model = entrainer_modele(X_train, Y_train)

    resultats_df, _ = resultats_statsmodels(X, Y)

    performance = evaluer_modele(model, X_test, Y_test)

    with st.container(border=True):

        col1, col2, col3, col4, col5 = st.columns(5)

        with col1:
            st.metric("Accuracy", f"{performance['accuracy']:.2%}")

        with col2:
            st.metric("Precision", f"{performance['precision']:.2%}")

        with col3:
            st.metric("Recall", f"{performance['recall']:.2%}")

        with col4:
            st.metric("F1", f"{performance['f1']:.2%}")

        with col5:
            st.metric("AUC", f"{performance['auc']:.3f}")

    hypotheses = verifier_hypotheses(resultats_df, X_bancaires, X_macro)

    tab_perf, tab_hyp = st.tabs(["📈 Performance", "🎯 Hypothèses"])

    with tab_perf:

        col1, col2 = st.columns(2)

        with col1:
            st.pyplot(graphique_confusion(performance["confusion_matrix"]))

        with col2:
            st.pyplot(
                graphique_roc(
                    performance["fpr"], performance["tpr"], performance["auc"]
                )
            )

    with tab_hyp:

        col1, col2 = st.columns(2)

        with col1:

            st.subheader("H1 - Facteurs Bancaires")

            if hypotheses["h1_verifiee"]:
                st.success("✅ H1 Vérifiée")
            else:
                st.error("❌ H1 Non Vérifiée")

            if len(hypotheses["h1_significatives"]) > 0:

                st.dataframe(
                    hypotheses["h1_significatives"][
                        ["Variable", "Coefficient (β)", "P-value"]
                    ],
                    use_container_width=True,
                    height=250,
                )

        with col2:

            st.subheader("H2 - Facteurs Macroéconomiques")

            if hypotheses["h2_verifiee"]:
                st.success("✅ H2 Vérifiée")
            else:
                st.error("❌ H2 Non Vérifiée")

            if len(hypotheses["h2_significatives"]) > 0:

                st.dataframe(
                    hypotheses["h2_significatives"][
                        ["Variable", "Coefficient (β)", "P-value"]
                    ],
                    use_container_width=True,
                    height=250,
                )
