# Prédire le prix de vente d'une maison à Ames (Iowa)

Projet final **M3-IML** (Introduction au Machine Learning) · Mastère 1 Data Science & IA · 2026–2027
Auteur : Prince ALLARAMADJI · Sujet 2 : prédiction de prix (régression)

## Objectif
Une agence immobilière veut une estimation automatique et explicable du prix de vente d'une maison, pour accompagner ses estimations manuelles. Le modèle prédit `SalePrice` à partir de 79 caractéristiques (surface, qualité, quartier, année de construction, garage…).

## Données
- Jeu **House Prices – Advanced Regression Techniques** (Kaggle, Ames, Iowa) : 1 460 ventes, 79 variables.
- Téléchargement : https://www.kaggle.com/c/house-prices-advanced-regression-techniques/data (fichier `train.csv`, après avoir rejoint la compétition).
- Le fichier n'est pas versionné : le placer dans `data/train.csv`.

## Structure du dépôt
```
├── README.md
├── requirements.txt
├── data/                      # vide sur GitHub : y placer train.csv
├── notebooks/
│   ├── 01_pre_analyse.ipynb   # devoir 2 : audit qualité, cible, visualisations, stratégie de préparation
│   └── 02_modelisation.ipynb  # devoir 3 : pipeline, baseline, modèles, réglage, test, SHAP
├── models/
│   └── pipeline_ridge_final.joblib   # pipeline final sérialisé (généré par 02_modelisation.ipynb)
└── rapport/
    └── rapport.pdf            # rapport de 4 pages
```

## Reproduire les résultats
1. Installer les dépendances : `pip install -r requirements.txt`
2. Placer `train.csv` dans `data/`.
3. Exécuter `notebooks/01_pre_analyse.ipynb`, puis `notebooks/02_modelisation.ipynb` de haut en bas (`random_state=42` partout, résultats reproductibles).
Les notebooks fonctionnent aussi sur Google Colab (téléverser `train.csv` dans l'espace de fichiers).

## Méthode en bref
- **Cible** : modélisée en `log1p(SalePrice)` (asymétrie 1,88 → 0,12), via `TransformedTargetRegressor`.
- **Préparation** : règles métier (les `NaN` structurels deviennent « None »), 8 variables créées (`TotalSF`, `TotalBath`, `HouseAge`, `RemodAge`, `HasGarage`, `HasBsmt`, `HasFireplace`, `HasPool`), imputation de `LotFrontage` par la médiane du quartier, encodage ordinal des notes de qualité, one-hot des nominales, `log1p` des variables asymétriques. Tout ce qui est appris est dans un `Pipeline` (aucune fuite de données).
- **Validation** : découpage 80/20 stratifié sur des tranches de prix, test touché une seule fois ; `KFold(5)` sur le train ; réglage par `RandomizedSearchCV` sur le train seulement.
- **Métrique principale** : RMSE sur log(prix) (RMSLE), complétée par R² et MAE en dollars.

## Résultats clés
Validation croisée à 5 plis sur le train (moyenne ± écart-type) :

| Modèle | RMSLE | R² | MAE ($) |
|---|---|---|---|
| Baseline (moyenne) | 0,403 ± 0,019 | −0,04 ± 0,03 | 56 881 ± 3 345 |
| **Ridge réglé** | **0,109 ± 0,007** | **0,931 ± 0,015** | **14 084 ± 673** |
| Random Forest réglé | 0,130 ± 0,005 | 0,891 ± 0,013 | 16 593 ± 789 |
| Gradient Boosting réglé | 0,123 ± 0,006 | 0,907 ± 0,019 | 16 007 ± 763 |

Modèle final : **Ridge réglé**. Sur le test sans l'Id 1299 (maison aberrante extrapolée à environ 2 M$ par le modèle linéaire) : RMSLE 0,124, R² 0,938, MAE 11 968 $. Sur le test complet, Ridge est pénalisé par cette seule maison (RMSLE 0,193) : un garde-fou est recommandé pour les maisons hors de la plage d'entraînement. Détails, analyse d'erreurs et SHAP : voir `rapport/rapport.pdf`.

## Utilisation de l'IA générative
Un assistant d'IA générative (Claude, Anthropic) a été utilisé comme aide à la rédaction du code et des commentaires. Le code a été relu, exécuté, vérifié et compris par l'auteur.
