import streamlit as st
import pandas as pd
import pickle
import numpy as np

# --- PAGE CONFIG ---
st.set_page_config(page_title="Iris Classifier", page_icon="🌸")

# Module-level constant for the model path
MODEL_PATH = "iris_model.pkl"

# Standard labels for the Iris dataset
TARGET_NAMES = ['Setosa', 'Versicolor', 'Virginica']

# --- LOAD THE TRAINED MODEL ---
@st.cache_resource
def load_model():
    try:
        with open(MODEL_PATH, 'rb') as file:
            return pickle.load(file)
    except FileNotFoundError:
        st.error(f"Model file '{MODEL_PATH}' not found!")
        return None


@st.cache_data
def predict(_model, input_data):
    """Run inference once and return both the predicted class and probabilities.

    The leading underscore on `_model` tells Streamlit's cache to skip hashing
    that argument (sklearn models are not hashable), while still using the other
    arguments as the cache key.
    """
    probability = _model.predict_proba(input_data)[0]
    predicted_index = np.argmax(probability)
    return predicted_index, probability


model = load_model()

# --- UI INTERFACE ---
st.title("🌸 Iris Species Predictor")
st.markdown("""
This app uses a **Logistic Regression** model to predict the species of an Iris flower 
based on its physical measurements.
""")

# --- PREDICTION LOGIC ---
if model is not None:
    # Sidebar for user inputs – only rendered when the model is available
    st.sidebar.header("Input Floral Features")

    def get_user_input():
        # Ranges aligned with standard Iris dataset measurements
        sepal_length = st.sidebar.slider("Sepal Length (cm)", 4.0, 8.0, 5.8)
        sepal_width = st.sidebar.slider("Sepal Width (cm)", 2.0, 4.5, 3.0)
        petal_length = st.sidebar.slider("Petal Length (cm)", 1.0, 7.0, 4.3)
        petal_width = st.sidebar.slider("Petal Width (cm)", 0.1, 2.5, 1.3)

        return np.array([[sepal_length, sepal_width, petal_length, petal_width]])

    input_data = get_user_input()

    if st.button("Predict Species"):
        predicted_index, probability = predict(model, input_data)
        species = TARGET_NAMES[predicted_index]

        # Display Results
        st.success(f"### Result: {species}")

        # Visualizing probabilities – build Series directly, no transpose needed
        st.write("#### Prediction Probabilities:")
        prob_series = pd.Series(probability, index=TARGET_NAMES)
        st.bar_chart(prob_series)
else:
    st.warning(f"Please upload '{MODEL_PATH}' to the directory to enable predictions.")