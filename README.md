# ML-Model-Deployment

A machine learning model deployment project using **Streamlit** to create interactive web applications for ML predictions.

## 🌸 Iris Species Predictor

Predicts the species of an Iris flower (Setosa, Versicolor, or Virginica) based on its physical measurements using a Logistic Regression model.

### Features

- Interactive sliders for sepal/petal length and width
- Real-time species prediction
- Prediction probability bar chart

### Setup & Usage

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the app:**
   ```bash
   streamlit run app.py
   ```

3. Open your browser at `http://localhost:8501`, adjust the flower measurements in the sidebar, and click **Predict Species**.

## Requirements

- Python 3.7+
- streamlit
- pandas
- numpy
- scikit-learn 1.6.1