<!--
  📌 À pousser à la racine du repo Default_credit_prediction_using_machine_learning
     (remplace le README.md existant — les liens relatifs pointent vers les fichiers du repo).
-->
# 💳 Credit Default Risk Modeling — Binary Classification

<div align="center">

**[🇬🇧 English](#english)** · **[🇫🇷 Français](#francais)**

</div>

<div align="center">

[![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![statsmodels](https://img.shields.io/badge/statsmodels-Logit%20%2B%20audit-7A9EBF?style=for-the-badge)](https://www.statsmodels.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F79302?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-GridSearchCV-643C69?style=for-the-badge)](https://xgboost.readthedocs.io/)
[![LightGBM](https://img.shields.io/badge/LightGBM-RandomizedSearchCV-00A67D?style=for-the-badge)](https://lightgbm.readthedocs.io/)
[![SHAP](https://img.shields.io/badge/SHAP-global-1F77B4?style=for-the-badge)](https://shap.readthedocs.io/)
[![LIME](https://img.shields.io/badge/LIME-local-84CC16?style=for-the-badge)](https://github.com/marcotcr/lime)

</div>

---

<a id="english"></a>

# 🇬🇧 English

**Binary classification of credit card payment default**, with rigorous statistical modeling, hyperparameter-optimized boosting, and full model interpretability (LIME + SHAP).

## 🎯 Objectives

- Build a robust classifier to identify customers at risk of payment default.
- Analyze the explanatory factors of default risk to understand the business drivers.
- Evaluate performance rigorously and deliver reliable **local and global** interpretations of predictions.

## 🏢 Business problem

A financial company wants to anticipate customer payment defaults from their characteristics (payment history, credit amount, demographics…), in order to identify risky customers, optimize collection strategies and improve credit-portfolio management.

## 📂 Data

- **Dataset**: [Credit Card Default Dataset (UCI)](https://www.kaggle.com/datasets/uciml/default-of-credit-card-clients-dataset) — 30,000 clients from Taiwan, payment history, credit limit, demographics (23 raw features, 59 after encoding).
- **Class imbalance**: ~22% of defaults — handled with **oversampling, undersampling and SMOTE**, and the accuracy/recall trade-off is explicitly measured (see Results).
- A complete automated EDA is provided: [`my_data_report (1).html`](<my_data_report (1).html>) (ydata-profiling report).

## 🛠️ Methodology

1. **Data preparation** — quality checks (missing values, outliers, typing), exploratory analysis, resampling strategies for class imbalance.
2. **Statistical modeling — logistic regression (statsmodels `Logit`)** — variable selection, interpretation of coefficients, and a **full assumptions audit**: multicollinearity (**VIF**), linearity, significance tests, outliers, **Durbin–Watson** autocorrelation.
3. **Boosting — XGBoost & LightGBM** — hyperparameter optimization via **GridSearchCV** (540 candidates, 1,620 fits) and **RandomizedSearchCV** (30 candidates).
4. **Random Forest** — with and without hyperparameter tuning.
5. **Evaluation** — confusion matrices, precision/recall/F1, **ROC curves & AUC**, comparison original vs. resampled data.
6. **Interpretability** — **LIME** for local (instance-level) explanations, **SHAP** for global variable impacts.

## 📊 Results (from the notebook)

| Model | Data | Accuracy | ROC AUC | Recall (class 1) |
|-------|------|----------|---------|------------------|
| Logistic regression | Original | 0.82 | 0.76 | 0.20 |
| Logistic regression | Undersampled | 0.75 | — | 0.59 |
| Random Forest | Original | 0.81 | — | 0.36 |
| XGBoost | Original (test) | 0.82 | **0.78** | 0.36 |
| LightGBM | Original (train) | 0.85 | 0.89 | 0.44 |

> 💡 The resampling analysis shows the classic imbalanced-learning trade-off: undersampling **triples default-class recall (0.20 → 0.59)** at the cost of ~7 points of accuracy — a deliberate business choice (missed defaults cost more than false alarms), made explicit rather than hidden.

## 📈 Key visualizations

- Histograms of defaults by customer segment, correlation heatmaps.
- Comparative ROC curves for all models.
- Logistic-regression coefficient plots.
- LIME instance explanations and SHAP summary/dependence plots.

## 📁 Repository structure

```text
Default_credit_prediction_using_machine_learning/
├── README.md                     # this file
├── my_data_report (1).html       # automated EDA report (ydata-profiling)
├── Default_credit.zip            # full analysis notebook: Default_credit.ipynb
└── .gitignore
```

> 📌 The notebook (96 MB with embedded outputs) is packaged as a zip to keep the repo light. Download `Default_credit.zip`, extract and open `Default_credit.ipynb` in Jupyter/Colab.

📚 Part of my main portfolio: [machine-learning](https://github.com/yimgakevin/machine-learning) — 15+ ML/DL/bioinformatics projects.

---

<a id="francais"></a>

# 🇫🇷 Français

**Classification binaire du défaut de paiement carte de crédit**, avec modélisation statistique rigoureuse, boosting optimisé en hyperparamètres et explicabilité complète (LIME + SHAP).

## 🎯 Objectifs

- Construire un classifieur robuste pour identifier les clients à risque de défaut de paiement.
- Analyser les facteurs explicatifs de ce risque pour en comprendre les déterminants métier.
- Évaluer rigoureusement les performances et livrer des interprétations **locales et globales** fiables des prédictions.

## 🏢 Problème métier

Une société financière souhaite anticiper les défauts de paiement de ses clients à partir de leurs caractéristiques (historique de paiement, montant du crédit, profil démographique…), afin d'identifier les clients à risque, d'optimiser les stratégies de recouvrement et d'améliorer la gestion du portefeuille de crédit.

## 📂 Données

- **Jeu de données** : [Credit Card Default Dataset (UCI)](https://www.kaggle.com/datasets/uciml/default-of-credit-card-clients-dataset) — 30 000 clients taïwanais, historique de paiement, limite de crédit, données démographiques (23 variables brutes, 59 après encodage).
- **Déséquilibre des classes** : ~22 % de défauts — traité par **oversampling, undersampling et SMOTE**, avec mesure explicite du compromis précision/rappel (voir Résultats).
- Une EDA automatisée complète est fournie : [`my_data_report (1).html`](<my_data_report (1).html>) (rapport ydata-profiling).

## 🛠️ Méthodologie

1. **Préparation des données** — contrôles qualité (valeurs manquantes, valeurs aberrantes, typage), analyse exploratoire, stratégies de rééchantillonnage du déséquilibre.
2. **Modélisation statistique — régression logistique (statsmodels `Logit`)** — sélection des variables, interprétation des coefficients et **audit complet des hypothèses** : multicolinéarité (**VIF**), linéarité, tests de significativité, valeurs aberrantes, autocorrélation (**Durbin–Watson**).
3. **Boosting — XGBoost & LightGBM** — optimisation des hyperparamètres via **GridSearchCV** (540 candidats, 1 620 ajustements) et **RandomizedSearchCV** (30 candidats).
4. **Random Forest** — avec et sans optimisation des hyperparamètres.
5. **Évaluation** — matrices de confusion, précision/rappel/F1, **courbes ROC & AUC**, comparaison données originales vs. rééchantillonnées.
6. **Explicabilité** — **LIME** pour les explications locales (par instance), **SHAP** pour l'impact global des variables.

## 📊 Résultats (issus du notebook)

| Modèle | Données | Accuracy | ROC AUC | Rappel (classe 1) |
|--------|---------|----------|---------|-------------------|
| Régression logistique | Originale | 0,82 | 0,76 | 0,20 |
| Régression logistique | Undersampled | 0,75 | — | 0,59 |
| Random Forest | Originale | 0,81 | — | 0,36 |
| XGBoost | Originale (test) | 0,82 | **0,78** | 0,36 |
| LightGBM | Originale (train) | 0,85 | 0,89 | 0,44 |

> 💡 L'analyse du rééchantillonnage met en évidence le compromis classique de l'apprentissage déséquilibré : l'undersampling **triple le rappel de la classe défaut (0,20 → 0,59)** au prix de ~7 points d'accuracy — un choix métier délibéré (un défaut manqué coûte plus cher qu'une fausse alerte), rendu explicite plutôt que caché.

## 📈 Visualisations clés

- Histogrammes des défauts par segment client, heatmaps de corrélations.
- Courbes ROC comparatives de tous les modèles.
- Tracés des coefficients de la régression logistique.
- Explications LIME par instance et tracés résumé/dépendance SHAP.

## 📁 Structure du dépôt

```text
Default_credit_prediction_using_machine_learning/
├── README.md                     # ce fichier
├── my_data_report (1).html       # rapport EDA automatisé (ydata-profiling)
├── Default_credit.zip            # notebook complet d'analyse : Default_credit.ipynb
└── .gitignore
```

> 📌 Le notebook (96 Mo avec sorties embarquées) est packaged en zip pour alléger le dépôt. Téléchargez `Default_credit.zip`, extrayez et ouvrez `Default_credit.ipynb` dans Jupyter/Colab.

📚 Fait partie de mon portfolio principal : [machine-learning](https://github.com/yimgakevin/machine-learning) — 15+ projets ML/DL/bio-informatique.
