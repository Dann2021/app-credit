# =============================================================
# traitement.py
# Fonctions de traitement des données, modélisation et graphiques
# Mémoire : Analyse de l'efficacité de la gestion du risque
#           de crédit : Cas des banques du Gabon
# =============================================================

import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    auc,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
import statsmodels.api as sm
from statsmodels.tools.sm_exceptions import ConvergenceWarning

# Supprimer les avertissements de convergence de statsmodels
warnings.filterwarnings("ignore", category=ConvergenceWarning)

# Style global des graphiques
sns.set_theme(style="whitegrid", palette="muted")


# =============================================================
# 1. CHARGEMENT ET FILTRAGE DES DONNÉES
# =============================================================


def convert_dataset(dataset):
    """
    Charge le fichier Excel et extrait uniquement les banques gabonaises.
    Les banques gabonaises sont identifiées par un code commençant par '400'.

    Paramètre : dataset → fichier Excel (chemin ou objet uploadé via Streamlit)
    Retour    : DataFrame filtré sur les banques gabonaises
    """
    df = pd.read_excel(dataset)

    # Filtrer les banques dont le code commence par '400' (Gabon)
    gabon_data = df[df["Code"].astype(str).str.startswith("400")].copy()

    # Réinitialiser l'index pour éviter les problèmes d'indexation
    gabon_data = gabon_data.reset_index(drop=True)

    return gabon_data


def get_variable_descriptions():
    """
    Retourne un DataFrame décrivant chaque variable du dataset.
    Ce tableau de correspondances sert de guide de lecture à l'utilisateur.
    """
    data = {
        "Variable": [
            "Code",
            "Année",
            "CAR",
            "ROA",
            "Taill",
            "Tang",
            "Spread",
            "TPIB",
            "RpretD",
            "Rprov",
            "TB",
            "RWAB",
            "CAPITAUX PROPRES AU SENS DU REGLEMENT COBAC R-93/02",
            "7 Créances en souffrance",
        ],
        "Description": [
            "Identifiant de la banque",
            "Année d'observation",
            "Ratio de fonds propres (Capital Adequacy Ratio)",
            "Rentabilité des actifs (Return on Assets)",
            "Taille de la banque (logarithme du total actif)",
            "Ratio d'actifs tangibles",
            "Spread de taux d'intérêt",
            "Taux de croissance du PIB réel",
            "Ratio prêts sur dépôts",
            "Ratio de provisionnement pour créances douteuses",
            "Total du bilan",
            "Actifs pondérés par les risques bancaires",
            "Capitaux propres réglementaires (COBAC R-93/02)",
            "Montant des créances en souffrance (PNP)",
        ],
        "Rôle dans le modèle": [
            "Identifiant — non utilisé dans le modèle",
            "Identifiant temporel — non utilisé dans le modèle",
            "Variable explicative — Facteur bancaire (solvabilité) → H1",
            "Variable explicative — Facteur bancaire (rentabilité) → H1",
            "Variable explicative — Facteur bancaire (taille) → H1",
            "Variable explicative — Facteur bancaire (tangibilité) → H1",
            "Variable explicative — Facteur bancaire (spread de taux) → H1",
            "Variable explicative — Facteur macroéconomique (croissance) → H2",
            "Variable de contrôle — Qualité du portefeuille de crédit",
            "Variable dépendante — Proxy du risque de crédit (seuil 10%)",
            "Variable de contrôle — Taille du bilan",
            "Variable de contrôle — Actifs pondérés (Bâle III)",
            "Variable de contrôle — Fonds propres réglementaires (COBAC)",
            "Variable clé — Prêts non performants (PNP)",
        ],
    }
    return pd.DataFrame(data)


# =============================================================
# 2. PRÉPARATION DES DONNÉES POUR LE MODÈLE
# =============================================================


def preparer_donnees(dataset):
    """
    Prépare les données pour l'estimation du modèle Logit en 3 étapes :
      1. Création de la variable dépendante binaire Y
      2. Sélection des variables explicatives X (H1 + H2)
      3. Division train/test (80% / 20%)

    Retour : dictionnaire contenant toutes les données nécessaires au modèle
    """
    # Charger les données gabonaises
    gabon = convert_dataset(dataset)

    # --- Étape 1 : Variable dépendante Y (binaire) ---
    # Y = 1 → banque en difficulté : ratio de provisionnement Rprov > 10%
    # Y = 0 → banque saine         : ratio de provisionnement Rprov ≤ 10%
    # Justification du seuil 10% : Kouemou Watcho (2024), banques CEMAC
    gabon["Y"] = (gabon["Rprov"] > 0.10).astype(int)

    # --- Étape 2 : Variables explicatives ---

    # H1 — Facteurs spécifiques aux banques
    X_bancaires = ["CAR", "ROA", "Taill", "Tang", "Spread"]

    # H2 — Facteurs macroéconomiques
    X_macro = ["TPIB"]

    # Combinaison des deux groupes de variables
    X = gabon[X_bancaires + X_macro]
    Y = gabon["Y"]

    # --- Étape 3 : Division train/test ---
    # 80% pour l'entraînement, 20% pour le test
    # stratify=Y : préserve la proportion de Y=1 dans les deux ensembles
    # random_state=42 : reproductibilité des résultats
    try:
        X_train, X_test, Y_train, Y_test = train_test_split(
            X, Y, test_size=0.2, random_state=42, stratify=Y
        )
    except ValueError:
        # Si la stratification échoue (trop peu de cas Y=1), on fait sans
        X_train, X_test, Y_train, Y_test = train_test_split(
            X, Y, test_size=0.2, random_state=42
        )

    return {
        "gabon": gabon,  # Dataset complet avec Y
        "X": X,  # Toutes les variables explicatives
        "Y": Y,  # Variable dépendante complète
        "X_train": X_train,  # Données d'entraînement (80%)
        "X_test": X_test,  # Données de test (20%)
        "Y_train": Y_train,  # Y entraînement
        "Y_test": Y_test,  # Y test
        "X_bancaires": X_bancaires,  # Noms des variables bancaires (H1)
        "X_macro": X_macro,  # Noms des variables macroéconomiques (H2)
    }


# =============================================================
# 3. STATISTIQUES DESCRIPTIVES
# =============================================================


def statistiques_descriptives(gabon):
    """
    Calcule les statistiques descriptives des variables clés :
    nombre d'observations, moyenne, écart-type, min, quartiles, max.

    Retour : DataFrame avec les statistiques formatées
    """
    # Variables d'intérêt pour l'analyse descriptive
    vars_key = ["CAR", "ROA", "Taill", "Tang", "Spread", "TPIB", "RpretD", "Rprov"]

    stats = gabon[vars_key].describe().round(4)

    # Renommer les lignes pour un affichage lisible
    stats.index = [
        "Observations",
        "Moyenne",
        "Écart-type",
        "Minimum",
        "Q1 (25%)",
        "Médiane (50%)",
        "Q3 (75%)",
        "Maximum",
    ]

    return stats


# =============================================================
# 4. MODÈLE LOGISTIQUE
# =============================================================


def entrainer_modele(X_train, Y_train):
    """
    Entraîne le modèle de régression logistique binaire avec sklearn.
    Utilisé pour les prédictions et l'évaluation des performances.

    Paramètres :
        X_train → variables explicatives d'entraînement
        Y_train → variable dépendante d'entraînement
    Retour : modèle entraîné (objet sklearn)
    """
    model = LogisticRegression(
        random_state=42,  # Reproductibilité
        max_iter=1000,  # Nb max d'itérations pour la convergence
        solver="lbfgs",  # Algorithme adapté aux petits datasets
    )
    model.fit(X_train, Y_train)
    return model


def resultats_statsmodels(X, Y):
    """
    Estime le modèle Logit avec statsmodels pour l'inférence statistique.
    Statsmodels fournit les p-values et intervalles de confiance,
    contrairement à sklearn qui est orienté prédiction.

    Retour :
        resultats_df → tableau des coefficients, odds ratios, p-values
        result       → objet statsmodels complet (pour usage avancé)
    """
    # Ajouter la constante (intercept β₀) au modèle
    X_const = sm.add_constant(X)

    # Estimation par maximum de vraisemblance
    # disp=0 supprime l'affichage de la progression dans la console
    model_sm = sm.Logit(Y, X_const)
    result = model_sm.fit(disp=0, maxiter=1000)

    # Construire le tableau de résultats (on exclut la constante, index 0)
    resultats_df = pd.DataFrame(
        {
            "Variable": list(X.columns),
            "Coefficient (β)": result.params[1:].round(4).values,
            "Odds Ratio (exp(β))": np.exp(result.params[1:]).round(4).values,
            "P-value": result.pvalues[1:].round(4).values,
            "Significatif (p<0.05)": [
                "✅ Oui" if p < 0.05 else "❌ Non" for p in result.pvalues[1:]
            ],
        }
    )

    return resultats_df, result


def evaluer_modele(model, X_test, Y_test):
    """
    Évalue les performances prédictives du modèle sur les données de test.

    Calcule :
    - Matrice de confusion (vrais/faux positifs et négatifs)
    - Courbe ROC et AUC (capacité discriminante)
    - Précision, rappel, F1-score

    Retour : dictionnaire de toutes les métriques de performance
    """
    # Prédictions des classes (0 ou 1)
    Y_pred = model.predict(X_test)

    # Probabilités d'appartenir à la classe Y=1 (défaut)
    Y_proba = model.predict_proba(X_test)[:, 1]

    # Matrice de confusion
    cm = confusion_matrix(Y_test, Y_pred)

    # Courbe ROC et AUC
    # Protection contre le cas où Y_test n'aurait qu'une seule classe
    try:
        fpr, tpr, _ = roc_curve(Y_test, Y_proba)
        auc_score = auc(fpr, tpr)
    except ValueError:
        # Modèle aléatoire par défaut si la courbe ROC ne peut être calculée
        fpr, tpr = np.array([0, 1]), np.array([0, 1])
        auc_score = 0.5

    # Métriques de performance (zero_division=0 pour éviter les erreurs)
    accuracy = accuracy_score(Y_test, Y_pred)
    precision = precision_score(Y_test, Y_pred, zero_division=0)
    recall = recall_score(Y_test, Y_pred, zero_division=0)
    f1 = f1_score(Y_test, Y_pred, zero_division=0)

    return {
        "Y_pred": Y_pred,
        "Y_proba": Y_proba,
        "confusion_matrix": cm,
        "fpr": fpr,
        "tpr": tpr,
        "auc": auc_score,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def verifier_hypotheses(resultats_df, X_bancaires, X_macro):
    """
    Vérifie H1 et H2 à partir des résultats du modèle Logit.

    Règle de décision :
    - H1 vérifiée : au moins une variable bancaire est significative (p < 0.05)
    - H2 vérifiée : au moins une variable macroéconomique est significative (p < 0.05)

    Retour : dictionnaire avec les résultats et le statut de chaque hypothèse
    """
    # Variables bancaires → vérification de H1
    h1_vars = resultats_df[resultats_df["Variable"].isin(X_bancaires)].copy()
    h1_sig = h1_vars[h1_vars["P-value"] < 0.05]

    # Variables macroéconomiques → vérification de H2
    h2_vars = resultats_df[resultats_df["Variable"].isin(X_macro)].copy()
    h2_sig = h2_vars[h2_vars["P-value"] < 0.05]

    return {
        "h1_variables": h1_vars.reset_index(drop=True),
        "h1_significatives": h1_sig.reset_index(drop=True),
        "h1_verifiee": len(h1_sig) > 0,
        "h2_variables": h2_vars.reset_index(drop=True),
        "h2_significatives": h2_sig.reset_index(drop=True),
        "h2_verifiee": len(h2_sig) > 0,
    }


# =============================================================
# 5. FONCTIONS GRAPHIQUES
# =============================================================


def graphique_distribution_Y(gabon):
    """
    Graphique en barres de la répartition de la variable dépendante Y.
    Vert = banques saines (Y=0) | Rouge = banques en difficulté (Y=1)
    """
    counts = gabon["Y"].value_counts().sort_index()
    labels = ["Saine (Y=0)", "En difficulté (Y=1)"]
    colors = ["#2ecc71", "#e74c3c"]

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(
        labels, counts.values, color=colors, edgecolor="white", linewidth=1.5, width=0.5
    )

    # Afficher le nombre d'observations sur chaque barre
    for bar, val in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.3,
            f"{val} obs.",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=11,
        )

    ax.set_title(
        "Distribution de la variable dépendante Y",
        fontsize=13,
        fontweight="bold",
        pad=15,
    )
    ax.set_ylabel("Nombre d'observations")
    ax.set_ylim(0, counts.max() + 12)
    sns.despine()
    plt.tight_layout()
    return fig


def graphique_histogrammes(gabon):
    """
    Histogrammes des 6 variables explicatives principales.
    La ligne rouge pointillée indique la moyenne de chaque variable.
    """
    vars_plot = ["CAR", "ROA", "Taill", "Tang", "Spread", "TPIB"]
    titres = {
        "CAR": "Ratio fonds propres (CAR)",
        "ROA": "Rentabilité des actifs (ROA)",
        "Taill": "Taille — log(total actif)",
        "Tang": "Ratio actifs tangibles",
        "Spread": "Spread de taux d'intérêt",
        "TPIB": "Croissance du PIB (%)",
    }

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()

    for i, var in enumerate(vars_plot):
        données = gabon[var].dropna()
        axes[i].hist(données, bins=15, color="#3498db", edgecolor="white", alpha=0.85)
        axes[i].axvline(
            données.mean(),
            color="#e74c3c",
            linestyle="--",
            linewidth=1.5,
            label=f"Moy. = {données.mean():.3f}",
        )
        axes[i].set_title(titres[var], fontsize=10, fontweight="bold")
        axes[i].set_xlabel("Valeur")
        axes[i].set_ylabel("Fréquence")
        axes[i].legend(fontsize=8)

    plt.suptitle(
        "Distribution des variables explicatives — Banques gabonaises (2009–2023)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    return fig


def graphique_correlation(gabon):
    """
    Heatmap de la matrice de corrélation entre variables.
    Permet de détecter la multicolinéarité potentielle.
    Rouge = corrélation négative | Vert = corrélation positive.
    Une corrélation > 0.8 entre deux variables explicatives est problématique.
    """
    vars_corr = ["CAR", "ROA", "Taill", "Tang", "Spread", "TPIB", "Y"]
    corr = gabon[vars_corr].corr().round(2)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="RdYlGn",
        center=0,
        ax=ax,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8, "label": "Coefficient de corrélation"},
    )
    ax.set_title(
        "Matrice de corrélation des variables du modèle", fontsize=13, fontweight="bold"
    )
    plt.tight_layout()
    return fig


def graphique_coefficients(resultats_df):
    """
    Graphique horizontal des coefficients β du modèle Logit.
    Rouge (β > 0) : la variable augmente le risque de défaut.
    Vert  (β < 0) : la variable réduit le risque de défaut.
    La ligne pointillée à β = 0 représente l'absence d'effet.
    """
    from matplotlib.patches import Patch

    coefs = resultats_df["Coefficient (β)"]
    vars_ = resultats_df["Variable"]
    colors = ["#e74c3c" if c > 0 else "#2ecc71" for c in coefs]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(vars_, coefs, color=colors, edgecolor="white", height=0.5)
    ax.axvline(x=0, color="black", linestyle="--", linewidth=1.2)

    ax.set_title("Coefficients β du modèle Logit", fontsize=13, fontweight="bold")
    ax.set_xlabel("Valeur du coefficient (β)")

    légende = [
        Patch(color="#e74c3c", label="β > 0 → augmente le risque"),
        Patch(color="#2ecc71", label="β < 0 → réduit le risque"),
    ]
    ax.legend(handles=légende, loc="lower right", fontsize=9)
    sns.despine()
    plt.tight_layout()
    return fig


def graphique_odds_ratios(resultats_df):
    """
    Graphique des Odds Ratios (exp(β)).
    OR > 1 : la variable multiplie la probabilité de défaut.
    OR < 1 : la variable réduit la probabilité de défaut.
    La ligne pointillée à OR = 1 est la ligne de référence (effet neutre).
    """
    from matplotlib.patches import Patch

    ors = resultats_df["Odds Ratio (exp(β))"]
    vars_ = resultats_df["Variable"]
    colors = ["#e74c3c" if o > 1 else "#2ecc71" for o in ors]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(vars_, ors, color=colors, edgecolor="white", height=0.5)
    ax.axvline(
        x=1, color="black", linestyle="--", linewidth=1.2, label="OR = 1 (effet neutre)"
    )

    ax.set_title("Odds Ratios — exp(β)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Odds Ratio")

    légende = [
        Patch(color="#e74c3c", label="OR > 1 → augmente le risque"),
        Patch(color="#2ecc71", label="OR < 1 → réduit le risque"),
    ]
    ax.legend(handles=légende, loc="lower right", fontsize=9)
    sns.despine()
    plt.tight_layout()
    return fig


def graphique_confusion(cm):
    """
    Heatmap de la matrice de confusion.
    Diagonale principale = bonnes prédictions.
    Hors diagonale = erreurs (faux positifs / faux négatifs).
    """
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        ax=ax,
        xticklabels=["Prédit : Sain (0)", "Prédit : Défaut (1)"],
        yticklabels=["Réel : Sain (0)", "Réel : Défaut (1)"],
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"shrink": 0.8},
    )
    ax.set_title("Matrice de Confusion", fontsize=13, fontweight="bold")
    ax.set_ylabel("Valeur Réelle", fontweight="bold")
    ax.set_xlabel("Valeur Prédite", fontweight="bold")
    plt.tight_layout()
    return fig


def graphique_roc(fpr, tpr, auc_score):
    """
    Courbe ROC (Receiver Operating Characteristic).

    - Axe X : Taux de Faux Positifs (1 - Spécificité)
    - Axe Y : Taux de Vrais Positifs (Rappel / Sensibilité)
    - Courbe proche du coin supérieur gauche = bon modèle
    - Diagonale pointillée = modèle aléatoire (AUC = 0.5)
    - AUC > 0.8 → bon modèle | AUC > 0.9 → excellent modèle
    """
    fig, ax = plt.subplots(figsize=(6, 5))

    ax.plot(
        fpr, tpr, color="#3498db", lw=2.5, label=f"Modèle Logit (AUC = {auc_score:.3f})"
    )
    ax.plot(
        [0, 1],
        [0, 1],
        color="gray",
        linestyle="--",
        lw=1.5,
        label="Modèle aléatoire (AUC = 0.500)",
    )
    ax.fill_between(fpr, tpr, alpha=0.08, color="#3498db")

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("Taux de Faux Positifs (1 – Spécificité)", fontweight="bold")
    ax.set_ylabel("Taux de Vrais Positifs (Sensibilité)", fontweight="bold")
    ax.set_title("Courbe ROC du Modèle Logit", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right")

    sns.despine()
    plt.tight_layout()
    return fig
