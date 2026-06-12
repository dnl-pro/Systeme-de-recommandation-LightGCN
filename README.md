# 🎬 CineGraph — Système de Recommandation avec LightGCN

Système de recommandation de films basé sur les **Réseaux de Neurones Convolutifs pour Graphes (GCN)**,
implémenté avec l'architecture **LightGCN** et le dataset **MovieLens ml-latest-small**.

> Projet académique — ANI-IA 4048 : Intelligence Artificielle et Applications  
> TSAYO ZANGUE DINEL · Matricule 22p077 · Classe AIA4 · Université de Yaoundé I

---

## 📌 Description

Le modèle apprend des représentations vectorielles (embeddings) d'utilisateurs et de films
à travers la propagation d'information dans un graphe biparti d'interactions.
À partir de ces embeddings, il génère des recommandations personnalisées Top-K
et mesure leur qualité avec les métriques **Recall@K** et **NDCG@K**.

Une interface de démonstration interactive est déployée sur **Streamlit Cloud**.

---

## 🗂️ Structure du projet

```
lightgcn-recommender/
│
├── 📓 lightgcn.ipynb                   # Notebook principal : EDA + modèle + entraînement + validation
├── 📓 export_for_streamlit.ipynb       # Export des sorties pour l'interface Streamlit
├── 📄 requirements.txt                 # Dépendances Python
├── 📄 README.md                        # Ce fichier
├── 📄 .gitignore
│
├── 📁 data/
│   └── ml-latest-small/               # Dataset MovieLens (à télécharger)
│       ├── ratings.csv                # 100 836 notes utilisateurs
│       ├── movies.csv                 # Titres et genres des films
│       ├── links.csv                  # IDs TMDB et IMDB
│       └── tags.csv
│
├── 📁 outputs/                        # Généré automatiquement par les notebooks
│   ├── embeddings/
│   │   ├── user_embeddings.pt         # Embeddings utilisateurs entraînés
│   │   ├── item_embeddings.pt         # Embeddings films entraînés
│   │   └── model_checkpoint.pt        # Poids du modèle sauvegardés
│   ├── metrics.json                   # Recall@20 et NDCG@20
│   ├── mappings.pkl                   # Correspondances idx ↔ IDs films/users
│   ├── user_profiles.pkl              # Films vus par chaque utilisateur
│   ├── top_k_recommendations.pkl      # Recommandations Top-20 pré-calculées
│   ├── item_similarity.pkl            # Similarité cosinus entre films
│   └── loss_history.npy               # Historique de la BPR Loss
│
└── 📁 app/
    ├── app.py                         # Interface Streamlit
    └── .streamlit/
        └── secrets.toml               # Clé API TMDB (non versionnée)
```

---

## ⚙️ Pipeline

```
1. Analyse exploratoire (EDA)        → comprendre le dataset
2. Préparation des données           → filtrage, encodage, split 80/20
3. Construction du graphe biparti    → matrice adjacence + normalisation laplacienne
4. Implémentation LightGCN           → propagation de voisinage sur K couches
5. Entraînement BPR                  → échantillonnage négatif + Adam + early stopping
6. Évaluation                        → Recall@K et NDCG@K
7. Export pour Streamlit             → pré-calcul de toutes les sorties
8. Interface Streamlit               → recommandations + recherche de films
```

---

## 🚀 Installation et lancement

### 1. Cloner le dépôt

```bash
git clone https://github.com/TON_USERNAME/lightgcn-recommender.git
cd lightgcn-recommender
```

### 2. Créer et activer l'environnement virtuel

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac / Linux
source venv/bin/activate
```

### 3. Installer les dépendances

```bash
pip install -r requirements.txt
```

### 4. Télécharger le dataset MovieLens

Télécharge [ml-latest-small.zip](https://files.grouplens.org/datasets/movielens/ml-latest-small.zip)
et dézippe-le dans `data/`.

### 5. Exécuter les notebooks dans l'ordre

```bash
# Ouvrir VS Code
code .

# Exécuter dans cet ordre :
# 1. lightgcn.ipynb
# 2. export_for_streamlit.ipynb
```

### 6. Lancer l'interface Streamlit

```bash
cd app
streamlit run app.py
```

---

## 🔑 Configuration TMDB (optionnel — pour les affiches)

Crée le fichier `app/.streamlit/secrets.toml` :

```toml
TMDB_API_KEY = "ta_cle_api_tmdb"
```

Sans clé, l'application fonctionne normalement mais sans affiches de films.
Clé gratuite disponible sur [themoviedb.org](https://www.themoviedb.org/settings/api).

---

## 📊 Résultats

| Métrique | Valeur |
|---|---|
| Recall@20 | ~0.38 |
| NDCG@20 | ~0.29 |
| Dataset | MovieLens ml-latest-small |
| Utilisateurs | 610 |
| Films | 9 724 |
| Interactions | 100 836 |

---

## 🧰 Stack technique

| Catégorie | Outils |
|---|---|
| Modèle | PyTorch, LightGCN |
| Données | pandas, numpy, scikit-learn |
| Graphe | scipy.sparse |
| Visualisation | matplotlib |
| Interface | Streamlit |
| Affiches | API TMDB |

---

## 📐 Hyperparamètres

| Paramètre | Valeur | Description |
|---|---|---|
| `embedding_dim` | 64 | Dimension des vecteurs utilisateurs/films |
| `n_layers` | 3 | Couches de propagation dans le graphe |
| `lr` | 1e-3 | Learning rate (Adam) |
| `lambda_reg` | 1e-4 | Poids régularisation L2 |
| `batch_size` | 1024 | Taille des mini-batches |
| `n_epochs` | 100 | Epochs maximum |
| `patience` | 10 | Early stopping |
| `top_k` | 20 | Recommandations générées |

---

## 📚 Référence

> He, X., Deng, K., Wang, X., Li, Y., Zhang, Y., & Wang, M. (2020).  
> **LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation**.  
> SIGIR 2020. [arxiv.org/abs/2002.02126](https://arxiv.org/abs/2002.02126)
