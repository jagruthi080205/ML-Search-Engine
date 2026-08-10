import re
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.metrics.pairwise import cosine_similarity
from rank_bm25 import BM25Okapi

st.set_page_config(page_title="2-Stage ML Search Engine", page_icon="🔍", layout="wide")

st.title("🔍 2-Stage Hybrid Search & Re-Ranker Engine")
st.write("Uses **Stage 1 (BM25 Retrieval)** to quickly pull candidate products, followed by **Stage 2 (Gradient Boosting Re-Ranking)** for precise ranking.")

@st.cache_resource
def load_artifacts():
    model = joblib.load('search_reranker_model.pkl')
    vectorizer = joblib.load('tfidf_vectorizer.pkl')
    titles = joblib.load('product_titles.pkl')
    
    tokenized_corpus = [title.lower().split() for title in titles]
    bm25 = BM25Okapi(tokenized_corpus)
    product_vectors = vectorizer.transform(titles)
    
    return model, vectorizer, titles, bm25, product_vectors

def highlight_terms(text, query_terms):
    """Highlights query words in yellow within the product title."""
    for term in set(query_terms):
        if len(term) > 1: # Skip single character noise
            pattern = re.compile(re.escape(term), re.IGNORECASE)
            text = pattern.sub(lambda m: f"<mark style='background-color: #fef08a; padding: 2px 4px; border-radius: 4px;'>{m.group(0)}</mark>", text)
    return text

ranker, vectorizer, product_titles, bm25, product_vectors = load_artifacts()

query = st.text_input("Enter search query:", placeholder="e.g. ceiling fan with light")

col_a, col_b = st.columns(2)
with col_a:
    candidate_pool_size = st.slider("Stage 1 Candidate Pool Size (BM25 Retrieval):", min_value=10, max_value=100, value=50)
with col_b:
    top_k = st.slider("Stage 2 Display Results (Final ML Re-ranked):", min_value=1, max_value=10, value=5)

if st.button("Search", type="primary") or query:
    if len(query.strip()) > 0:
        q_tokens = query.lower().split()
        
        # --- STAGE 1: FAST CANDIDATE RETRIEVAL (BM25) ---
        bm25_scores = bm25.get_scores(q_tokens)
        top_candidate_indices = np.argsort(bm25_scores)[::-1][:candidate_pool_size]
        
        # --- STAGE 2: FEATURE EXTRACTION & ML RE-RANKING FOR CANDIDATES ONLY ---
        q_vec = vectorizer.transform([query])
        q_token_set = set(q_tokens)
        
        candidates = []
        for idx in top_candidate_indices:
            title = product_titles[idx]
            t_tokens = set(title.lower().split())
            overlap = len(q_token_set.intersection(t_tokens)) / max(len(q_token_set), 1)
            tfidf_score = cosine_similarity(q_vec, product_vectors[idx]).flatten()[0]
            
            candidates.append({
                'product_title': title,
                'bm25_score': bm25_scores[idx],
                'tfidf_score': tfidf_score,
                'token_overlap': overlap,
                'query_len': len(q_tokens),
                'title_len': len(title.split())
            })
        
        df_candidates = pd.DataFrame(candidates)
        features = ['bm25_score', 'tfidf_score', 'token_overlap', 'query_len', 'title_len']
        
        # Predict relevance using ML Re-ranker
        df_candidates['predicted_score'] = ranker.predict(df_candidates[features])
        
        # Final Sort
        results = df_candidates.sort_values(by='predicted_score', ascending=False).head(top_k)
        
        st.subheader(f"Top {top_k} Results (Re-ranked from top {candidate_pool_size} candidates) for: '{query}'")
        for i, row in enumerate(results.itertuples(), 1):
            highlighted_title = highlight_terms(row.product_title, q_tokens)
            with st.container():
                st.markdown(f"### #{i} {highlighted_title}", unsafe_allow_html=True)
                col1, col2, col3 = st.columns(3)
                col1.metric("ML Re-Ranker Score", f"{row.predicted_score:.4f}")
                col2.metric("BM25 Score (Stage 1)", f"{row.bm25_score:.2f}")
                col3.metric("TF-IDF Vector Score", f"{row.tfidf_score:.2f}")
                st.divider()