# 🔍 2-Stage Hybrid Search & Machine Learning Re-Ranker Engine

An end-to-end Machine Learning search engine that combines **Stage 1 Lexical Retrieval (BM25)** with **Stage 2 ML-driven Re-Ranking (Gradient Boosting & TF-IDF)** to deliver precise product ranking recommendations.

🚀 **Live Interactive App:** [2-Stage ML Search Engine App](https://ml-search-engine-fygxdskyrokjv8eevqgswn.streamlit.app/)

---

## 🌟 Key Architecture & Pipeline Overview

Standard keyword search often struggles with ranking accuracy when candidate pools scale into thousands of products. This application implements a **2-stage retrieval and re-ranking architecture** similar to production search pipelines used by e-commerce giants.

### 1. Stage 1: Candidate Pool Retrieval (BM25 Algorithm)
* Rapidly filters thousands of candidate products down to a top candidate pool ($N \approx 10 - 100$).
* Uses exact keyword matching and term frequency-inverse document frequency weighting via `rank-bm25`.

### 2. Stage 2: Machine Learning Re-Ranking
* Extracts statistical and semantic relevance features for every candidate item retrieved in Stage 1.
* Computes real-time **TF-IDF Vector Cosine Similarity** between the user query and candidate titles.
* Feeds candidate feature vectors into a trained **Gradient Boosting Re-Ranker Model** (`scikit-learn`) to output a final ML relevance score.
* Re-orders candidates based on predicted score to present the final top results to the user.

---

## 🛠️ Tech Stack & Libraries

* **Frontend / Deployment:** Streamlit, Streamlit Cloud
* **Machine Learning & NLP:** Scikit-Learn, Rank-BM25, Joblib
* **Data Manipulation:** Pandas, NumPy
* **Language:** Python 3.10+

---

## 📂 Repository Structure
ext
├── app.py                      # Main Streamlit web application
├── requirements.txt            # Python environment dependencies
├── .python-version             # Python version specification
├── product_titles.pkl          # Saved product title dataset artifact
├── tfidf_vectorizer.pkl        # Trained TF-IDF vectorizer artifact
├── search_reranker_model.pkl   # Saved Gradient Boosting re-ranker model
└── README.md                   # Project documentation


---

## 👤 Author
* **Jagruthi Boyapati**
* GitHub: [@jagruthi080205](https://github.com/jagruthi080205)
