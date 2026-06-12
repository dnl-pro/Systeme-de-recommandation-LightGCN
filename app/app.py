"""
app.py — Interface Streamlit LightGCN
Charge les fichiers pré-calculés par export_for_streamlit.ipynb
Lance avec : streamlit run app.py (depuis le dossier app/)
"""

import streamlit as st
import torch
import pandas as pd
import numpy as np
import json
import pickle
import os
import requests
from PIL import Image
from io import BytesIO

# ── Configuration ─────────────────────────────────────────────
st.set_page_config(
    page_title="CineGraph — LightGCN",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.join(BASE_DIR, '..')
OUT_DIR  = os.path.join(ROOT_DIR, 'outputs')
EMB_DIR  = os.path.join(OUT_DIR, 'embeddings')

TMDB_KEY  = st.secrets.get("870d3f7b8eeb7a875b5a601da8257038", "")
TMDB_BASE = "https://api.themoviedb.org/3"
TMDB_IMG  = "https://image.tmdb.org/t/p/w300"

# ── CSS ───────────────────────────────────────────────────────
st.markdown("""
<style>
  .metric-card {
    background: white; border: 0.5px solid #E0DED8;
    border-radius: 10px; padding: 12px 16px;
    text-align: center; margin-bottom: 8px;
  }
  .metric-val   { font-size: 26px; font-weight: 700; color: #3C3489; }
  .metric-label { font-size: 11px; color: #888780; margin-top: 2px; }
  .film-title   { font-size: 12px; font-weight: 600; color: #2C2C2A;
                  margin-top: 6px; line-height: 1.3; }
  .film-score   { font-size: 11px; color: #3C3489; font-weight: 500; margin-top: 3px; }
  .film-genre   { font-size: 10px; color: #888780; }
  .no-poster    { background: #F1EFE8; border-radius: 8px; height: 155px;
                  display: flex; align-items: center; justify-content: center;
                  color: #B4B2A9; font-size: 26px; }
  .section-hdr  { font-size: 14px; font-weight: 600; color: #3C3489;
                  border-left: 3px solid #3C3489; padding-left: 8px; margin-bottom: 10px; }
  .tag          { display: inline-block; background: #EEEDFE; color: #3C3489;
                  border-radius: 20px; padding: 3px 10px; font-size: 11px; margin: 2px; }
  .sim-score    { font-size: 10px; color: #0F6E56; font-weight: 600; }
  div[data-testid="stImage"] img { border-radius: 8px; }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
# CHARGEMENT — tout mis en cache pour démarrage rapide
# ══════════════════════════════════════════════════════════════

@st.cache_resource
def load_embeddings():
    user_emb = torch.load(os.path.join(EMB_DIR, 'user_embeddings.pt'), weights_only=True)
    item_emb = torch.load(os.path.join(EMB_DIR, 'item_embeddings.pt'), weights_only=True)
    return user_emb, item_emb

@st.cache_data
def load_mappings():
    with open(os.path.join(OUT_DIR, 'mappings.pkl'), 'rb') as f:
        return pickle.load(f)

@st.cache_data
def load_metrics():
    with open(os.path.join(OUT_DIR, 'metrics.json')) as f:
        return json.load(f)

@st.cache_data
def load_user_profiles():
    with open(os.path.join(OUT_DIR, 'user_profiles.pkl'), 'rb') as f:
        return pickle.load(f)

@st.cache_data
def load_recommendations():
    with open(os.path.join(OUT_DIR, 'top_k_recommendations.pkl'), 'rb') as f:
        return pickle.load(f)

@st.cache_data
def load_similarity():
    with open(os.path.join(OUT_DIR, 'item_similarity.pkl'), 'rb') as f:
        return pickle.load(f)

@st.cache_data
def load_movies():
    data_dir = os.path.join(ROOT_DIR, 'data', 'ml-latest-small')
    return pd.read_csv(os.path.join(data_dir, 'movies.csv'))

@st.cache_data(show_spinner=False)
def fetch_poster(tmdb_id):
    """Récupère l'affiche via TMDB. Retourne None si absente."""
    if not TMDB_KEY or not tmdb_id:
        return None
    try:
        r = requests.get(
            f"{TMDB_BASE}/movie/{int(tmdb_id)}?api_key={TMDB_KEY}",
            timeout=4
        )
        if r.status_code == 200:
            path = r.json().get('poster_path')
            if path:
                return TMDB_IMG + path
    except Exception:
        pass
    return None


# ── Chargement global ─────────────────────────────────────────
try:
    user_emb, item_emb = load_embeddings()
    mappings    = load_mappings()
    metrics     = load_metrics()
    profiles    = load_user_profiles()
    all_recs    = load_recommendations()
    item_sim    = load_similarity()
    movies_df   = load_movies()

    film_table  = mappings['film_table']
    item2idx    = mappings['item2idx']
    N_USERS     = mappings['N_USERS']
    N_ITEMS     = mappings['N_ITEMS']
    DATA_OK     = True
except Exception as e:
    DATA_OK = False
    ERR_MSG = str(e)


# ══════════════════════════════════════════════════════════════
# UTILITAIRES
# ══════════════════════════════════════════════════════════════

def show_poster(tmdb_id, width=130):
    """Affiche l'affiche ou une icône neutre si absente."""
    url = fetch_poster(tmdb_id) if tmdb_id else None
    if url:
        try:
            r   = requests.get(url, timeout=4)
            img = Image.open(BytesIO(r.content))
            st.image(img, width=width)
            return
        except Exception:
            pass
    st.markdown("<div class='no-poster'>🎬</div>", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("## 🎬 CineGraph")
    st.markdown("<span style='color:#888780;font-size:12px'>LightGCN · MovieLens</span>",
                unsafe_allow_html=True)
    st.divider()

    if not DATA_OK:
        st.error(f"Erreur de chargement :\n{ERR_MSG}")
        st.info("Exécute d'abord `export_for_streamlit.ipynb`")
        st.stop()

    # Sélecteur utilisateur
    st.markdown("**Utilisateur**")
    selected = st.selectbox(
        "", [f"Utilisateur #{i}" for i in range(min(100, N_USERS))],
        label_visibility="collapsed"
    )
    user_idx = int(selected.split("#")[1])

    st.divider()

    # Métriques
    st.markdown("**Performance du modèle**")
    st.markdown(f"""
    <div class='metric-card'>
      <div class='metric-val'>{metrics.get('recall_20', 0):.3f}</div>
      <div class='metric-label'>Recall@20</div>
    </div>
    <div class='metric-card'>
      <div class='metric-val'>{metrics.get('ndcg_20', 0):.3f}</div>
      <div class='metric-label'>NDCG@20</div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    # Hyperparamètres
    st.markdown("**Hyperparamètres**")
    st.markdown(f"""<span style='font-size:12px;color:#5F5E5A'>
    Couches GCN : <b>{metrics.get('n_layers', 3)}</b><br>
    Dim embedding : <b>{metrics.get('embedding_dim', 64)}</b><br>
    Utilisateurs : <b>{N_USERS:,}</b><br>
    Films : <b>{N_ITEMS:,}</b><br>
    Interactions : <b>{metrics.get('n_interactions', 0):,}</b>
    </span>""", unsafe_allow_html=True)

    st.divider()
    top_k = st.slider("Recommandations (K)", 5, 20, 10)

    # Statut TMDB
    st.divider()
    if TMDB_KEY:
        st.markdown("🟢 <span style='font-size:11px;color:#0F6E56'>Affiches TMDB actives</span>",
                    unsafe_allow_html=True)
    else:
        st.markdown("🟡 <span style='font-size:11px;color:#854F0B'>Sans clé TMDB</span>",
                    unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
# ONGLETS
# ══════════════════════════════════════════════════════════════

tab1, tab2 = st.tabs(["🎯  Recommandations", "🔍  Recherche de films"])


# ─────────────────────────────────────────────────────────────
# ONGLET 1 — RECOMMANDATIONS
# ─────────────────────────────────────────────────────────────
with tab1:

    # Profil utilisateur
    profile = profiles.get(user_idx, [])
    if profile:
        st.markdown("<div class='section-hdr'>Films notés par cet utilisateur</div>",
                    unsafe_allow_html=True)
        tags    = ""
        n_total = len(profile)
        for p in profile[:8]:
            short = p['title'][:28] + "…" if len(p['title']) > 28 else p['title']
            tags += f"<span class='tag'>{short}</span> "
        if n_total > 8:
            tags += f"<span class='tag'>+{n_total-8} autres</span>"
        st.markdown(tags, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Recommandations pré-calculées — instantané
    recs = all_recs.get(user_idx, [])[:top_k]
    st.markdown(f"<div class='section-hdr'>Top-{top_k} recommandations — LightGCN</div>",
                unsafe_allow_html=True)

    if not recs:
        st.warning("Aucune recommandation pour cet utilisateur.")
    else:
        for row_start in range(0, len(recs), 5):
            cols = st.columns(5)
            for ci, rec in enumerate(recs[row_start:row_start+5]):
                with cols[ci]:
                    st.markdown("<div style='text-align:center'>", unsafe_allow_html=True)
                    show_poster(rec.get('tmdb_id'), width=130)
                    short = rec['title'][:32] + "…" if len(rec['title']) > 32 else rec['title']
                    genre = rec['genres'][:35] if rec['genres'] else ""
                    st.markdown(f"""
                      <div class='film-title'>{short}</div>
                      <div class='film-genre'>{genre}</div>
                      <div class='film-score'>Score : {rec['score']:.3f}</div>
                    """, unsafe_allow_html=True)
                    st.markdown("</div>", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# ONGLET 2 — RECHERCHE
# ─────────────────────────────────────────────────────────────
with tab2:

    st.markdown("<div class='section-hdr'>Rechercher un film</div>",
                unsafe_allow_html=True)
    query = st.text_input("", placeholder="Ex : Inception, Matrix, Toy Story…",
                          label_visibility="collapsed")

    if query.strip():
        matches = movies_df[movies_df['title'].str.contains(query, case=False, na=False)]

        if matches.empty:
            st.warning(f"Aucun résultat pour « {query} »")
        else:
            st.markdown(f"**{len(matches)} résultat(s)**")

            for _, film_row in matches.head(5).iterrows():
                movie_id = int(film_row['movieId'])
                title    = film_row['title']
                genres   = film_row['genres'].replace('|', ' · ')

                col_img, col_info = st.columns([1, 5])

                # Trouver le tmdb_id pour cette affiche
                item_idx_found = item2idx.get(movie_id)
                tmdb_id = film_table.get(item_idx_found, {}).get('tmdb_id') if item_idx_found is not None else None

                with col_img:
                    if tmdb_id:
                        show_poster(tmdb_id, width=80)

                with col_info:
                    st.markdown(f"**{title}**")
                    st.markdown(f"<span style='color:#888780;font-size:12px'>{genres}</span>",
                                unsafe_allow_html=True)
                    if item_idx_found is not None:
                        if st.button("Voir films similaires →", key=f"btn_{movie_id}"):
                            st.session_state['sel_item_idx'] = item_idx_found
                            st.session_state['sel_title']    = title
                    else:
                        st.markdown("<span style='color:#B91C1C;font-size:11px'>"
                                    "Absent des données d'interaction</span>",
                                    unsafe_allow_html=True)
                st.divider()

    # Films similaires
    if 'sel_item_idx' in st.session_state:
        iidx  = st.session_state['sel_item_idx']
        title = st.session_state['sel_title']

        similars = item_sim.get(iidx, [])
        if similars:
            st.markdown(f"<div class='section-hdr'>Films similaires à : {title}</div>",
                        unsafe_allow_html=True)
            st.markdown("<span style='color:#888780;font-size:11px'>"
                        "Similarité cosinus · embeddings LightGCN</span>",
                        unsafe_allow_html=True)

            cols = st.columns(5)
            for ci, sim in enumerate(similars[:10]):
                with cols[ci % 5]:
                    show_poster(sim.get('tmdb_id'), width=120)
                    short = sim['title'][:26] + "…" if len(sim['title']) > 26 else sim['title']
                    st.markdown(f"""
                      <div class='film-title'>{short}</div>
                      <div class='sim-score'>sim. {sim['sim']:.3f}</div>
                    """, unsafe_allow_html=True)

# ── Footer ─────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<span style='color:#888780;font-size:11px'>"
    "CineGraph · LightGCN · MovieLens ml-latest-small · "
    "TSAYO ZANGUE DINEL — 22p077 — AIA4"
    "</span>",
    unsafe_allow_html=True
)
