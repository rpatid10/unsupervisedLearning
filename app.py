import os, glob, hashlib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.decomposition import TruncatedSVD
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score

st.set_page_config(page_title="PaperLens | Research Discovery", page_icon="📚", layout="wide")

# ---------- Visual style ----------
st.markdown("""
<style>
.block-container {padding-top: 1.5rem; padding-bottom: 3rem; max-width: 1500px;}
.hero {padding: 1.4rem 1.7rem; border-radius: 18px; background: linear-gradient(115deg,#14213d,#304c89 65%,#5477b8); color: white; margin-bottom: 1rem;}
.hero h1 {font-size: 2.35rem; margin: 0; color: white;}
.hero p {font-size: 1rem; opacity: .9; margin: .35rem 0 0 0;}
.small-muted {color:#718096; font-size:.88rem;}
.paper-card {border:1px solid #e5eaf2; border-radius:14px; padding:1rem 1.1rem; margin:.6rem 0; background:rgba(255,255,255,.7);}
.pill {display:inline-block; padding:3px 9px; border-radius:20px; background:#e9efff; color:#29477f; font-size:.78rem; margin-right:6px;}
</style>
<div class="hero"><h1>📚 PaperLens</h1><p>Research discovery through semantic similarity, clustering and interactive visual analytics</p></div>
""", unsafe_allow_html=True)

# ---------- Data ----------
@st.cache_data(show_spinner="Loading research papers...")
def load_data():
    paths = glob.glob("data/*.csv")
    preferred = [p for p in paths if "starter_papers" not in p.lower()]
    path = preferred[0] if preferred else "data/starter_papers.csv"
    df = pd.read_csv(path)
    cols = {c.lower().strip(): c for c in df.columns}
    t = next((cols[x] for x in ["title", "titles", "paper_title"] if x in cols), None)
    a = next((cols[x] for x in ["abstract", "abstracts", "summary"] if x in cols), None)
    if not t or not a:
        raise ValueError("CSV must contain title/titles and abstract/abstracts columns.")
    out = df[[t, a]].rename(columns={t:"title", a:"abstract"}).dropna()
    out["title"] = out.title.astype(str).str.strip()
    out["abstract"] = out.abstract.astype(str).str.strip()
    out = out[(out.title != "") & (out.abstract != "")].drop_duplicates("title")
    out["text"] = out.title + ". " + out.abstract
    return out.head(5000).reset_index(drop=True), os.path.basename(path)

try:
    df, source_name = load_data()
except Exception as e:
    st.error(f"Could not load papers: {e}")
    st.stop()

@st.cache_resource(show_spinner="Creating text representations (first run may take a little time)...")
def build_model(texts):
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        vectors = model.encode(list(texts), normalize_embeddings=True, show_progress_bar=False)
        return "Sentence-BERT", model, vectors
    except Exception:
        tf = TfidfVectorizer(max_features=5000, stop_words="english", ngram_range=(1,2))
        vectors = normalize(tf.fit_transform(texts))
        return "TF-IDF baseline", tf, vectors

kind, encoder, X = build_model(tuple(df.text.tolist()))

# ---------- Sidebar controls ----------
st.sidebar.header("⚙️ Clustering controls")
algorithm = st.sidebar.selectbox("Clustering algorithm", ["K-Means", "Agglomerative", "DBSCAN"])
if algorithm in ["K-Means", "Agglomerative"]:
    k = st.sidebar.slider("Number of clusters", 2, 12, 6)
    eps, min_samples = .35, 4
else:
    eps = st.sidebar.slider("DBSCAN eps", 0.10, 1.00, 0.35, 0.05)
    min_samples = st.sidebar.slider("Minimum samples", 2, 12, 4)
    k = 6
viz_method = st.sidebar.radio("Cluster map projection", ["PCA / SVD (fast)", "t-SNE (detailed)"])
max_points = st.sidebar.slider("Points shown in map", 300, min(2000, len(df)), min(1200, len(df)), 100) if len(df) >= 300 else len(df)

# Stable cache key so changing controls recomputes clustering only when needed.
@st.cache_data(show_spinner="Forming clusters...")
def cluster_data(_matrix, algo, k_value, eps_value, min_value):
    if algo == "K-Means":
        labels = KMeans(n_clusters=k_value, random_state=42, n_init=10).fit_predict(_matrix)
    elif algo == "Agglomerative":
        dense = _matrix.toarray() if hasattr(_matrix, "toarray") else np.asarray(_matrix)
        # Cosine distance gives a useful comparison for text vectors.
        # Agglomerative clustering is quadratic in the number of papers.
        # Fit on a representative subset for responsiveness, then assign the
        # remaining papers to the nearest cluster centroid.
        fit_n = min(len(dense), 1800)
        try:
            base_labels = AgglomerativeClustering(n_clusters=k_value, linkage="average", metric="cosine").fit_predict(dense[:fit_n])
        except TypeError:
            base_labels = AgglomerativeClustering(n_clusters=k_value, linkage="average", affinity="cosine").fit_predict(dense[:fit_n])
        if fit_n == len(dense):
            labels = base_labels
        else:
            centers = np.vstack([dense[:fit_n][base_labels == c].mean(axis=0) for c in range(k_value)])
            sims = cosine_similarity(dense[fit_n:], centers)
            labels = np.concatenate([base_labels, sims.argmax(axis=1)])
    else:
        dense = _matrix.toarray() if hasattr(_matrix, "toarray") else np.asarray(_matrix)
        labels = DBSCAN(eps=eps_value, min_samples=min_value, metric="cosine").fit_predict(dense)
    return labels

# Convert matrix to deterministic bytes for Streamlit cache key.
X_for_cluster = X
labels = cluster_data(X_for_cluster, algorithm, k, eps, min_samples)
df["cluster"] = labels
cluster_count = len(set(labels) - {-1})
noise_count = int(np.sum(labels == -1))

# ---------- Top metrics ----------
a,b,c,d = st.columns(4)
a.metric("Papers analysed", f"{len(df):,}")
b.metric("Clusters found", f"{cluster_count}")
c.metric("Noise / unassigned", f"{noise_count:,}" if algorithm == "DBSCAN" else "—")
d.metric("Text representation", kind)
st.caption(f"Dataset: **{source_name}** · Maximum 5,000 records are loaded in this demo app")

# ---------- Tabs ----------
tab_overview, tab_map, tab_recommend, tab_explore, tab_about = st.tabs(["📊 Overview", "🧭 Cluster map", "🔎 Find papers", "🗂️ Explore clusters", "ℹ️ How it works"])

with tab_overview:
    st.subheader("Research landscape at a glance")
    left, right = st.columns([1.2, 1])
    counts = df[df.cluster != -1].groupby("cluster").size().reset_index(name="papers")
    counts["cluster_name"] = counts.cluster.map(lambda x: f"Cluster {x}")
    with left:
        if len(counts):
            fig = px.bar(counts, x="cluster_name", y="papers", color="cluster_name", text="papers",
                         title="How many papers are in each cluster", template="plotly_white")
            fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="Number of papers")
            st.plotly_chart(fig, use_container_width=True)
    with right:
        if len(counts):
            fig2 = px.pie(counts, names="cluster_name", values="papers", hole=.55,
                          title="Share of papers by cluster", template="plotly_white")
            fig2.update_traces(textposition="inside", textinfo="percent+label")
            st.plotly_chart(fig2, use_container_width=True)
    st.markdown("#### Sample papers from the dataset")
    st.dataframe(df[["title", "cluster"]].head(12), use_container_width=True, hide_index=True)

# ---------- Projection for visual map ----------
@st.cache_data(show_spinner="Preparing the 2D cluster map...")
def make_projection(_matrix, method, sample_ids):
    row_ids = np.asarray(sample_ids, dtype=int).ravel()
    mat = _matrix[row_ids]
    
    if method.startswith("PCA"):
        # TruncatedSVD works for sparse TF-IDF and dense embeddings.
        reducer = TruncatedSVD(n_components=2, random_state=42)
        coords = reducer.fit_transform(mat)
        return coords, "Component 1", "Component 2"
    # t-SNE works on a capped sample to keep the website responsive.
    dense = mat.toarray() if hasattr(mat, "toarray") else np.asarray(mat)
    perp = min(30, max(5, (len(sample_ids)-1)//3))
    coords = TSNE(n_components=2, random_state=42, init="pca", learning_rate="auto", perplexity=perp).fit_transform(dense)
    return coords, "t-SNE dimension 1", "t-SNE dimension 2"

with tab_map:
    st.subheader("Interactive map of research-paper clusters")
    st.write("Each dot represents one paper. Papers close together have more similar text representations. Select or hover over a dot to inspect its paper title.")
    rng = np.random.default_rng(42)
    sample_ids = np.sort(rng.choice(len(df), size=min(max_points, len(df)), replace=False)) if len(df) > max_points else np.arange(len(df))
    coords, xlab, ylab = make_projection(X, viz_method, tuple(sample_ids.tolist()))
    plot_df = pd.DataFrame({"x":coords[:,0], "y":coords[:,1], "title":df.iloc[sample_ids].title.values,
                            "abstract":df.iloc[sample_ids].abstract.values,
                            "cluster":df.iloc[sample_ids].cluster.astype(str).values})
    plot_df["cluster_label"] = plot_df.cluster.apply(lambda z: "Noise / unassigned" if z == "-1" else f"Cluster {z}")
    fig = px.scatter(plot_df, x="x", y="y", color="cluster_label", hover_name="title",
                     hover_data={"abstract":True,"x":False,"y":False,"cluster_label":True},
                     title=f"{algorithm} cluster formation · {viz_method}", template="plotly_white",
                     opacity=.78)
    fig.update_traces(marker=dict(size=8, line=dict(width=.4, color="white")))
    fig.update_layout(height=620, legend_title="Paper group", xaxis_title=xlab, yaxis_title=ylab)
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Note: PCA/SVD and t-SNE are 2D projections for visualization. They compress the original text vectors; apparent distances on the map are an approximation.")

with tab_recommend:
    st.subheader("Find papers by meaning")
    st.write("Enter a research question, topic, title or abstract. PaperLens ranks papers using cosine similarity.")
    query = st.text_area("Your research topic", "Deep learning methods for healthcare prediction", height=100)
    top_n = st.slider("Number of recommendations", 3, 15, 7, key="top_n")
    if st.button("✨ Recommend papers", type="primary", use_container_width=False):
        if not query.strip():
            st.warning("Please enter a topic or research question.")
        else:
            q = encoder.encode([query], normalize_embeddings=True) if kind == "Sentence-BERT" else encoder.transform([query])
            scores = cosine_similarity(q, X).ravel()
            ids = scores.argsort()[::-1][:top_n]
            st.success(f"Found {len(ids)} relevant papers")
            for rank, idx in enumerate(ids, 1):
                row = df.iloc[idx]
                sim = float(scores[idx])
                st.markdown(f'''<div class="paper-card"><span class="pill">Rank #{rank}</span><span class="pill">Cluster {int(row.cluster) if row.cluster != -1 else 'Noise'}</span><span class="pill">Similarity {sim:.1%}</span><h4 style="margin:.65rem 0 .35rem 0">{row.title}</h4><p style="margin:0;color:#526174">{row.abstract[:850]}{'…' if len(row.abstract)>850 else ''}</p></div>''', unsafe_allow_html=True)

with tab_explore:
    st.subheader("Explore a topic cluster")
    choices = sorted(df.cluster.unique().tolist())
    selected = st.selectbox("Choose a cluster", choices, format_func=lambda z: "Noise / unassigned" if z == -1 else f"Cluster {z}")
    subset = df[df.cluster == selected]
    st.metric("Papers in selected group", f"{len(subset):,}")
    search_in_cluster = st.text_input("Filter titles in this cluster", placeholder="e.g. neural networks")
    if search_in_cluster:
        subset = subset[subset.title.str.contains(search_in_cluster, case=False, na=False) | subset.abstract.str.contains(search_in_cluster, case=False, na=False)]
    st.dataframe(subset[["title", "abstract"]].head(150), use_container_width=True, hide_index=True)
    st.download_button("⬇️ Download papers in this cluster", subset[["title","abstract","cluster"]].to_csv(index=False),
                       f"paperlens_cluster_{selected}.csv", "text/csv")
    st.download_button("⬇️ Download all cluster assignments", df[["title","abstract","cluster"]].to_csv(index=False),
                       "paperlens_all_clusters.csv", "text/csv")

with tab_about:
    st.subheader("What is happening behind the scenes?")
    steps = [
        ("1", "Paper text", "Titles and abstracts are combined to describe each research paper."),
        ("2", "Text representation", "Sentence-BERT converts meaning into numerical vectors. If unavailable, TF-IDF is used as a baseline."),
        ("3", "Clustering", "K-Means, Agglomerative or DBSCAN groups papers with similar representations."),
        ("4", "2D visualization", "PCA/SVD or t-SNE compresses the vectors so the groups can be viewed on a map."),
        ("5", "Recommendation", "Cosine similarity ranks papers most related to the topic entered by the user.")]
    for n, title, desc in steps:
        st.markdown(f"**{n}. {title}**  \n{desc}")
    st.info("For final academic results, use the real Kaggle arXiv CSV. The included starter_papers.csv is only a small demonstration dataset; do not report its results as the Kaggle experiment.")

st.divider()
st.caption("PaperLens · Academic prototype for unsupervised learning and recommendation systems")
