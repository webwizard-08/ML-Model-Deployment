# ML-Model-Deployment

A collection of machine learning models deployed as interactive web apps using **Streamlit**.

## Apps

### 🌸 Iris Species Predictor
Predicts the species of an Iris flower based on physical measurements using Logistic Regression.

```bash
streamlit run app.py
```

### 🎬 Movie Recommendation System
Recommends movies similar to your selection using Content-Based Filtering with TF-IDF and Cosine Similarity.

```bash
# Build the recommendation model (first time only)
python build_movie_model.py

# Run the app
streamlit run movie_app.py
```

## Setup

```bash
pip install -r requirements.txt
```

## Requirements

- Python 3.8+
- streamlit
- pandas
- numpy
- scikit-learn