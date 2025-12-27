import gradio as gr
import numpy as np
import joblib

# Load model and scaler
model = joblib.load("breast_cancer_model.pkl")
scaler = joblib.load("scaler.pkl")

feature_names = [
    "radius_mean","texture_mean","perimeter_mean","area_mean","smoothness_mean",
    "compactness_mean","concavity_mean","concave points_mean","symmetry_mean",
    "fractal_dimension_mean","radius_se","texture_se","perimeter_se","area_se",
    "smoothness_se","compactness_se","concavity_se","concave points_se","symmetry_se",
    "fractal_dimension_se","radius_worst","texture_worst","perimeter_worst","area_worst",
    "smoothness_worst","compactness_worst","concavity_worst","concave points_worst",
    "symmetry_worst","fractal_dimension_worst"
]

# Prediction function
def predict(*args):
    data = np.array(args).reshape(1, -1)
    data_scaled = scaler.transform(data)
    pred = model.predict(data_scaled)[0]
    return "Malignant" if pred == 1 else "Benign"

with gr.Blocks(css="""
    .pink-outline input {
        border: 2px solid pink !important;   /* Pink border */
        border-radius: 8px;                  /* Rounded corners */
        padding: 5px;                         /* Space inside input */
    }
""") as demo:

    gr.Image("Breast Cancer Prediction.png", type="filepath")

    with gr.Column():
        # Assign class "pink-outline" to every Number input
        inputs = [gr.Number(label=feature, elem_classes="pink-outline") for feature in feature_names]

        predict_btn = gr.Button("Predict")
        output = gr.Textbox(label="Prediction Result", elem_classes="pink-outline-output")
        predict_btn.click(fn=predict, inputs=inputs, outputs=output)


demo.launch()
