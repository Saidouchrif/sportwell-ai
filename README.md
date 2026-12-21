# SportWell AI

**Apprentissage automatique pour la prédiction du bien-être étudiant**

![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![JupyterLab 4.4.3](https://img.shields.io/badge/JupyterLab-4.4.3-F37626?logo=jupyter&logoColor=white)
![Scikit-learn 1.6.1](https://img.shields.io/badge/Scikit--learn-1.6.1-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit 1.45.1](https://img.shields.io/badge/Streamlit-1.45.1-FF4B4B?logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-conteneur-2496ED?logo=docker&logoColor=white)

[Dépôt GitHub](https://github.com/Saidouchrif/sportwell-ai)

SportWell AI est un projet universitaire qui explore les liens entre la pratique sportive et le bien-être étudiant. Une application Streamlit permet d'estimer, à partir de cinq variables, un score de bien-être sur 100. Les résultats servent à étudier la démarche de modélisation et ses limites.

## Contexte académique

Le projet est issu d'une étude statistique menée dans le cadre du master **Transformation Digitale et Technologies du Sport (MTDTS)** à l'Institut des Sciences du Sport (I2S) de l'Université Hassan Ier, à Settat, au Maroc. L'étude portait sur les liens entre la pratique sportive et le bien-être à partir d'un questionnaire rempli par **40 étudiants de la promotion**.

SportWell AI prolonge cette étude par une initiative personnelle. Les connaissances statistiques acquises dans le module M113 ont été mobilisées dans un projet complet d'apprentissage automatique, de l'analyse exploratoire à l'intégration du modèle dans une application conteneurisée.

## Objectifs

- Appliquer les concepts statistiques à des données recueillies auprès d'étudiants.
- Explorer les relations entre la pratique sportive et le bien-être déclaré.
- Entraîner et comparer plusieurs modèles de régression.
- Évaluer les performances et les limites de généralisation.
- Proposer une application interactive de prédiction.
- Conteneuriser l'application et préparer son déploiement sur Render.

## Jeu de données

Le jeu d'étude compte **40 observations**, à raison d'une par participant, et sept variables. La cible, `Bien_etre_general`, représente un score de bien-être déclaré sur une échelle de **0 à 100**.

| Variable | Type | Rôle |
| --- | --- | --- |
| `Id` | Identifiant | Exclu de l'entraînement |
| `Age` | Quantitative | Entrée |
| `Sexe` | Qualitative nominale | Entrée |
| `Nombre_seances` | Quantitative discrète | Entrée |
| `Type_activite` | Qualitative nominale | Entrée |
| `Satisfaction_equipements` | Qualitative ordinale | Entrée |
| `Bien_etre_general` | Quantitative | Cible |

Les fichiers de données brutes et nettoyées sont privés. Leur accès et leur utilisation sont réservés aux personnes autorisées. Les résultats présentés ici sont agrégés.

## Architecture

Le notebook couvre l'analyse, l'évaluation et l'export du modèle. L'application charge ensuite cet export pour produire les estimations. Render correspond à la cible de déploiement.

```mermaid
flowchart TD
    questionnaire["Questionnaire"] --> raw["Données brutes"]
    raw --> eda["Analyse exploratoire"]
    eda --> cleaning["Nettoyage des données"]
    cleaning --> charts["Visualisation des données"]
    charts --> preprocessing["Définition du prétraitement"]
    preprocessing --> features["Sélection des variables"]
    features --> split["Séparation entraînement et test"]
    split --> cv["Validation croisée"]
    cv --> compare["Comparaison des modèles"]
    compare --> select["Sélection du modèle"]
    select --> evaluation["Évaluation sur le jeu de test"]
    evaluation --> export["Export Joblib"]
    export --> app["Application Streamlit"]
    app --> docker["Conteneur Docker"]
    docker -.-> render["Render · cible de déploiement"]
```

Pour chaque estimation, Streamlit construit une ligne de données à partir du formulaire et la transmet au pipeline déjà ajusté.

```mermaid
flowchart LR
    form["Saisie dans Streamlit"] --> columns["ColumnTransformer"]
    columns --> scale["Standardisation numérique"]
    columns --> nominal["Encodage nominal"]
    columns --> ordinal["Encodage ordinal"]
    scale --> forest["RandomForestRegressor"]
    nominal --> forest
    ordinal --> forest
    forest --> score["Score de bien-être estimé"]
```

## Préparation des données

Le notebook nettoie les espaces dans les libellés, vérifie les valeurs manquantes, les doublons, les modalités et les valeurs numériques, puis sauvegarde le CSV nettoyé localement. La sélection des entrées retient les cinq variables décrites ci-dessus.

| Composant | Variables | Traitement |
| --- | --- | --- |
| `StandardScaler` | `Age`, `Nombre_seances` | Centre et réduit les entrées numériques à partir des statistiques apprises à l'ajustement. |
| `OneHotEncoder` | `Sexe`, `Type_activite` | Encode les catégories nominales déclarées dans le notebook. Avec `drop="if_binary"`, une colonne est conservée pour chaque variable binaire. |
| `OrdinalEncoder` | `Satisfaction_equipements` | Encode cinq niveaux ordonnés, de « Très insatisfait(e) » à « Très satisfait(e) ». |
| `ColumnTransformer` | Les cinq entrées | Applique le traitement adapté à chaque groupe de colonnes et concatène les sorties. |

Les deux encodeurs signalent une erreur si une catégorie inconnue leur est transmise. Le formulaire Streamlit propose les modalités observées dans l'ensemble d'entraînement et utilise ses bornes d'âge et de nombre de séances.

Chaque estimateur est associé au préprocesseur dans un `Pipeline` Scikit-learn. En validation croisée, les paramètres appris par les transformations sont ajustés sur les seules observations d'entraînement de chaque pli, puis appliqués à son sous-ensemble de validation. Après la sélection, le pipeline final est ajusté sur les 32 observations d'entraînement avant d'évaluer les 8 observations de test. L'analyse exploratoire et les vérifications du jeu de données ont toutefois porté sur l'échantillon complet.

## Méthodologie

Il s'agit d'un **apprentissage supervisé par régression**. Le modèle apprend à estimer une cible numérique à partir des exemples du questionnaire dont le score est connu.

1. Le jeu de données est séparé aléatoirement avec `train_test_split`, selon une répartition **80/20** et avec `random_state=42`. Le jeu d'entraînement contient **32 observations** et le jeu de test en contient **8**.
2. Les quatre pipelines sont comparés sur le jeu d'entraînement avec `RepeatedKFold`. La validation croisée utilise **5 plis et 3 répétitions**, soit **15 évaluations par modèle**, avec `random_state=42`.
3. Le modèle retenu est celui qui obtient la **plus faible MAE moyenne** en validation croisée. Il est ensuite ajusté sur l'ensemble d'entraînement, puis évalué sur le jeu de test réservé.

La référence est un `DummyRegressor(strategy="mean")`, qui prédit la moyenne des scores du sous-ensemble utilisé pour l'ajustement. Les autres modèles évalués sont la régression linéaire, la régression Ridge (`alpha=1.0`) et la forêt aléatoire.

### Comparaison en validation croisée

| Modèle | MAE moyenne | Écart-type de la MAE | RMSE moyenne | R² moyen |
| --- | ---: | ---: | ---: | ---: |
| Forêt aléatoire | **23,195** | 6,349 | 27,405 | −0,452 |
| Régression Ridge | 23,318 | 6,911 | **26,844** | **−0,396** |
| Régression linéaire | 23,412 | 7,324 | 27,073 | −0,429 |
| Référence par la moyenne | 25,021 | 5,072 | 30,394 | −0,722 |

Les résultats sont ceux du notebook, arrondis à trois décimales. La forêt aléatoire est retenue pour sa MAE moyenne. La régression Ridge obtient la RMSE moyenne la plus faible et le R² moyen le plus élevé, lequel reste négatif. L'écart-type décrit la variabilité de la MAE entre plis et répétitions.

### Fonctionnement de la forêt aléatoire

Un arbre de régression découpe progressivement l'espace des variables en groupes et produit une estimation moyenne pour les observations qui atteignent une même feuille. La forêt est un **ensemble d'arbres**. Avec le *bagging*, chaque arbre est ajusté sur un échantillon *bootstrap*, obtenu par tirage avec remise dans le jeu d'entraînement. La forêt calcule ensuite la moyenne des prédictions des arbres. Cette moyenne peut réduire la variance par rapport à un arbre unique. La profondeur maximale et la taille minimale des feuilles limitent en plus la complexité de chaque arbre.

| Paramètre | Valeur utilisée | Effet |
| --- | --- | --- |
| `n_estimators` | `200` | Nombre d'arbres. |
| `max_depth` | `4` | Profondeur maximale de chaque arbre. |
| `min_samples_leaf` | `3` | Nombre minimal d'observations requis dans une feuille. |
| `random_state` | `42` | Graine de l'aléa de la forêt. |
| `n_jobs` | `1` | Calcul sur un seul travailleur. |
| `bootstrap` | `True` (par défaut) | Tirage avec remise pour l'ajustement de chaque arbre. |
| `max_samples` | `None` (par défaut) | Chaque échantillon bootstrap comporte autant de tirages que le jeu d'entraînement. |
| `max_features` | `1.0` (par défaut) | Toutes les variables transformées sont candidates à chaque partition. |
| `criterion` | `"squared_error"` (par défaut) | Les divisions des arbres reposent sur la réduction de l'erreur quadratique. |
| `min_samples_split` | `2` (par défaut) | Seuil minimal pour envisager une division, sous réserve de la taille minimale des feuilles. |

## Résultats sur le jeu de test

Le modèle évalué est le `RandomForestRegressor` sélectionné en validation croisée. Les chiffres ci-dessous portent uniquement sur les **8 observations du jeu de test**.

| Indicateur | Valeur | Interprétation |
| --- | ---: | --- |
| MAE | 21,4258 | Écart absolu moyen entre les scores observés et estimés, en points sur 100. |
| RMSE | 25,3796 | Racine de l'erreur quadratique moyenne, exprimée dans la même unité. La mise au carré donne davantage de poids aux grandes erreurs. |
| R² | 0,1592 | Compare la somme des erreurs quadratiques à celle d'une prédiction constante égale à la moyenne des valeurs observées sur le jeu évalué. Un score négatif indique une erreur quadratique supérieure à cette référence. |
| MAE de la référence | 24,4727 | Erreur du modèle constant qui prédit la moyenne des scores d'entraînement. |
| Réduction relative de la MAE | ≈ 12,45 % | Différence de MAE rapportée à la MAE de la référence, sur ce jeu de test. |

## Limites scientifiques

- **Taille et représentativité.** Les 40 observations proviennent d'une seule promotion. Le jeu de test ne compte que 8 observations, ce qui rend les estimations de performance sensibles au choix du découpage.
- **Généralisation.** Les quatre modèles ont un R² moyen négatif en validation croisée. Celui de la forêt aléatoire est de **−0,452**. Le R² positif sur le jeu de test décrit ce découpage et ne suffit pas à établir une généralisation robuste.
- **Écarts entre modèles.** La différence de MAE moyenne entre la forêt aléatoire et les deux régressions est inférieure à un quart de point. Ces écarts sont faibles au regard de la variabilité des scores entre plis.
- **Variables manquantes.** Le sommeil, le stress, la durée et l'intensité de l'entraînement, la nutrition et la charge académique pourraient contribuer à expliquer le bien-être.
- **Portée de l'évaluation.** L'exploration statistique et le nettoyage ont porté sur l'ensemble des données, y compris les observations ensuite réservées au test. Aucune validation externe n'a été réalisée.
- **Causalité.** Les associations observées dans ce questionnaire ne permettent pas d'établir un effet causal de la pratique sportive sur le bien-être.
- **Usage.** L'application est un prototype de recherche universitaire. Ses sorties sont indicatives et ne doivent servir ni à un diagnostic médical ni à une décision concernant un étudiant.

## Technologies

| Technologie | Version ou configuration du projet |
| --- | --- |
| Python | 3.11, image `python:3.11-slim` |
| Jupyter Notebook, JupyterLab et ipykernel | Notebook `.ipynb`, JupyterLab 4.4.3 et ipykernel 6.29.5 |
| Pandas et NumPy | 2.2.3 et 2.2.6 |
| Matplotlib et Seaborn | 3.10.3 et 0.13.2 |
| SciPy | 1.15.3 |
| Scikit-learn | 1.6.1 |
| Joblib | 1.5.1 |
| Streamlit | 1.45.1 |
| Docker et Docker Compose | Image Python et deux services locaux, `jupyter` et `streamlit`. Le projet ne fixe pas la version des outils Docker. |
| GitHub | Hébergement du code, branche principale `main`. |
| Render | Cible prévue pour le service web Docker. |

Les versions des paquets Python sont fixées dans le fichier de dépendances. [Consulter les dépendances](requirements.txt)

## Structure du dépôt

Arborescence des fichiers suivis par Git.

```text
sportwell-ai/
├── .dockerignore
├── .gitignore
├── Dockerfile
├── README.md
├── app.py
├── docker-compose.yml
├── model/
│   └── sportwell_pipeline.joblib
├── notebooks/
│   └── sportwell_model.ipynb
└── requirements.txt
```

Les données privées sont placées dans `data/raw/` et `data/processed/` en local. Les CSV de ces répertoires sont exclus du suivi Git et du contexte de construction Docker. [Règles Git](.gitignore) · [Règles Docker](.dockerignore)

## Installation et exécution locales

Installez Git et Docker avec le plugin Docker Compose v2, puis démarrez le moteur Docker.

```bash
git clone https://github.com/Saidouchrif/sportwell-ai.git
cd sportwell-ai
```

### Lancer l'application avec le modèle existant

Streamlit charge `model/sportwell_pipeline.joblib` au démarrage. Avec un exemplaire autorisé de cet artefact, l'application se lance sans le fichier d'entraînement.

```bash
docker compose up --build -d streamlit
docker compose logs --tail=50 streamlit
```

Ouvrez l'application sur [localhost:7860](http://localhost:7860). Renseignez les cinq champs du formulaire, puis cliquez sur **Estimer le bien-être**. Le résultat s'affiche sur 100. Les métriques du jeu de test figurent dans la barre latérale. [Code de l'application](app.py)

### Reproduire l'entraînement avec JupyterLab

1. Placez une copie autorisée du CSV privé dans `data/raw/M113_Sport_BienEtre_RAW.csv`. Le notebook attend un CSV UTF‑8, avec `;` comme séparateur et `,` comme séparateur décimal.
2. Démarrez JupyterLab avec les commandes suivantes.

   ```bash
   docker compose up --build -d jupyter
   docker compose logs --tail=50 jupyter
   ```

3. Ouvrez [localhost:8888/lab](http://localhost:8888/lab). Si JupyterLab demande un jeton, récupérez-le dans les journaux du service et gardez-le confidentiel.
4. Ouvrez `notebooks/sportwell_model.ipynb`, choisissez le noyau **Python 3 (ipykernel)**, puis exécutez le notebook du début à la fin avec **Run → Run All Cells**.
5. Le notebook crée `data/processed/students_cleaned.csv` et écrit le pipeline ajusté dans `model/sportwell_pipeline.joblib`. Cette opération remplace l'artefact local existant. Le montage du dépôt dans `/app` rend ces deux sorties accessibles sur la machine hôte. Si Streamlit tourne déjà, redémarrez son service pour recharger le modèle.

   ```bash
   docker compose restart streamlit
   ```

Pour suivre les journaux en direct et arrêter les services, utilisez les commandes ci-dessous. `Ctrl+C` quitte le suivi des journaux.

```bash
docker compose logs -f --tail=50 jupyter streamlit
docker compose stop
```

Les ports sont publiés sur l'interface locale `127.0.0.1` par Docker Compose. [Configuration des services](docker-compose.yml)

## Déploiement sur Render

Aucune URL Render de production n'a été vérifiée. La configuration ci-dessous décrit le service web correspondant au conteneur du dépôt.

| Réglage | Valeur |
| --- | --- |
| Type de service et environnement | **Web Service**, runtime **Docker** |
| Source et branche | Dépôt GitHub, branche `main` |
| Dockerfile | `./Dockerfile` à la racine |
| Démarrage | Commande `CMD` du Dockerfile, qui lance Streamlit sur `0.0.0.0:7860` |
| Variable d'environnement | Configurer `PORT=7860` dans Render pour correspondre au port fixé par la commande de démarrage. L'application ne requiert aucun jeton d'API. |
| Données d'exécution | L'image doit contenir l'artefact autorisé à l'emplacement attendu. Les CSV privés, le notebook et JupyterLab ne sont pas nécessaires au service web. |

Le déploiement concerne uniquement l'application Streamlit. La commande par défaut et les règles d'exclusion sont définies dans le dépôt. [Dockerfile](Dockerfile) · [Déploiement Docker sur Render](https://render.com/docs/docker) · [Configuration des ports Render](https://render.com/docs/web-services#port-binding)

Si l'offre gratuite est utilisée, Render met le service en veille après 15 minutes sans trafic entrant. La première requête suivante peut attendre environ une minute. Le stockage local est éphémère et les heures gratuites sont limitées par espace de travail. [Limites de l'offre gratuite Render](https://render.com/docs/free)

## Confidentialité et usage responsable

- **Données des participants.** Les données brutes et nettoyées, les réponses individuelles et les identifiants doivent rester dans un environnement autorisé. Les sorties de notebook, y compris les tableaux et graphiques au niveau individuel, doivent être vérifiées avant tout partage. Les sorties enregistrées dans le notebook suivi par Git contiennent actuellement des informations individuelles et doivent être traitées avant toute nouvelle diffusion.
- **Artefact du modèle.** L'export contient le préprocesseur, la forêt ajustée, des métadonnées issues de l'entraînement et les métriques de test. Il dérive d'un échantillon de petite taille. Sa présence dans le dépôt ne constitue pas une preuve d'autorisation de diffusion. Vérifier cette autorisation et évaluer le risque de divulgation avant toute publication ou mise en ligne.
- **Secrets et utilisation.** Les clés, jetons et autres identifiants de connexion doivent rester hors du dépôt, des journaux partagés et des captures d'écran. La démonstration peut être utilisée avec des profils fictifs dans le cadre pédagogique.

## Feuille de route

| Version | Priorités |
| --- | --- |
| **V1 · Preuve de concept** | Analyse statistique, comparaison de pipelines de régression, application Streamlit et conteneurisation Docker. |
| **V2 · Enrichissement des données** | Recruter un échantillon plus large et plus représentatif, incluant plusieurs filières. Documenter le sommeil, le stress, la durée et l'intensité de l'entraînement, la nutrition et la charge académique. Recourir à un instrument de mesure du bien-être validé et respecter le consentement et la confidentialité des participants. |
| **V3 · Optimisation des modèles** | Construire et évaluer de nouvelles variables, tester d'autres algorithmes de régression et explorer le réglage des hyperparamètres avec `GridSearchCV` ou `RandomizedSearchCV`. Utiliser une validation croisée imbriquée pour évaluer le réglage et mieux étudier l'incertitude et la robustesse. |
| **V4 · Validation scientifique** | Évaluer le modèle sur un échantillon externe, étudier les biais et l'équité, documenter la reproductibilité et rédiger un rapport scientifique. |

## Auteur

**Said Ouchrif**

Master Transformation Digitale et Technologies du Sport (MTDTS), Institut des Sciences du Sport (I2S Settat), Université Hassan Ier, Maroc.

Module M113 · Analyse des données sportives.
