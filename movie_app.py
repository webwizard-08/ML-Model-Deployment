import streamlit as st
import pandas as pd
import pickle
import os

# --- PAGE CONFIG ---
st.set_page_config(page_title="Movie Recommender", page_icon="🎬")

# --- LOAD THE RECOMMENDATION MODEL ---
@st.cache_resource
def load_model():
    model_path = "movie_recommendation_model.pkl"
    if os.path.exists(model_path):
        with open(model_path, "rb") as file:
            return pickle.load(file)
    else:
        st.error(f"Model file '{model_path}' not found!")
        return None


model = load_model()

# --- UI INTERFACE ---
st.title("🎬 Movie Recommendation System")
st.markdown("""
This app uses **Content-Based Filtering** with TF-IDF and Cosine Similarity
to recommend movies similar to your selection.
""")

if model is not None:
    movies_df = model["movies"]
    similarity_matrix = model["similarity_matrix"]

    # Sidebar for user inputs
    st.sidebar.header("Choose a Movie")
    selected_movie = st.sidebar.selectbox(
        "Select a movie you like:", movies_df["title"].tolist()
    )
    num_recommendations = st.sidebar.slider(
        "Number of recommendations:", 1, 10, 5
    )

    if st.button("Get Recommendations"):
        # Find the index of the selected movie
        movie_idx = movies_df[movies_df["title"] == selected_movie].index[0]

        # Get similarity scores for the selected movie
        similarity_scores = list(enumerate(similarity_matrix[movie_idx]))

        # Sort by similarity (descending), skip the movie itself
        similarity_scores = sorted(
            similarity_scores, key=lambda x: x[1], reverse=True
        )
        # Skip index 0 since it's the selected movie itself
        top_matches = similarity_scores[1 : num_recommendations + 1]

        # Display selected movie info
        st.write("---")
        st.write(f"#### Because you liked: *{selected_movie}*")
        selected_info = movies_df.iloc[movie_idx]
        st.write(f"**Genres:** {selected_info['genres']}")
        st.write(f"**Description:** {selected_info['description']}")

        # Display recommendations
        st.write("---")
        st.write("#### 🎯 Recommended Movies:")

        for rank, (idx, score) in enumerate(top_matches, 1):
            movie = movies_df.iloc[idx]
            st.write(f"**{rank}. {movie['title']}** (Match: {score:.0%})")
            st.write(f"   *Genres:* {movie['genres']}")
            st.write(f"   *{movie['description']}*")
            st.write("")

        # Show similarity scores as a bar chart
        st.write("#### 📊 Similarity Scores:")
        rec_data = pd.DataFrame(
            {
                "Movie": [movies_df.iloc[idx]["title"] for idx, _ in top_matches],
                "Similarity": [score for _, score in top_matches],
            }
        )
        rec_data = rec_data.set_index("Movie")
        st.bar_chart(rec_data)
else:
    st.warning(
        "Please run 'python build_movie_model.py' first to generate the model file."
    )
