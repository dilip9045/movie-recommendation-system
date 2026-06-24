import streamlit as st
import pickle
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="🎬 Movie Recommendation System",
    page_icon="🎬",
    layout="wide"
)

# -----------------------------
# Load Data
# -----------------------------
movies = pickle.load(open("movies_df.pkl", "rb"))
indices = pickle.load(open("indices.pkl", "rb"))
tfidf_matrix = pickle.load(open("tfidf_matrix.pkl", "rb"))

# -----------------------------
# Recommendation Function
# -----------------------------
def recommend(movie_name):

    idx = indices[movie_name]

    similarity = cosine_similarity(
        tfidf_matrix[idx],
        tfidf_matrix
    )

    scores = list(enumerate(similarity[0]))

    scores = sorted(
        scores,
        key=lambda x: x[1],
        reverse=True
    )[1:11]

    recommended = []

    for i in scores:
        recommended.append(movies.iloc[i[0]]["title"])

    return recommended


# -----------------------------
# Header
# -----------------------------
st.title("🎬 Movie Recommendation System")

st.markdown(
"""
Find movies similar to your favourite movie using **Machine Learning & TF-IDF Similarity**.
"""
)

st.divider()

# -----------------------------
# Search Section
# -----------------------------
selected_movie = st.selectbox(
    "🔍 Search Movie",
    movies["title"].values
)

if st.button("✨ Recommend Movies", use_container_width=True):

    with st.spinner("Finding similar movies..."):

        recommendations = recommend(selected_movie)

    st.success("Recommendations Ready!")

    st.subheader("🎥 Recommended Movies")

    col1, col2 = st.columns(2)

    for i, movie in enumerate(recommendations):

        if i % 2 == 0:
            with col1:
                st.info(movie)
        else:
            with col2:
                st.info(movie)

st.divider()

st.caption("Developed using Streamlit | Movie Recommendation System")