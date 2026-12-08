
import os
import threading

# --------------------------------------------------
# 1. LIMIT TENSORFLOW RESOURCE USAGE
# These must be set before importing TensorFlow.
# --------------------------------------------------

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_NUM_INTRAOP_THREADS"] = "1"
os.environ["TF_NUM_INTEROP_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from flask import Flask, request, render_template_string

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# --------------------------------------------------
# 2. TENSORFLOW CONFIGURATION
# --------------------------------------------------

try:
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
except RuntimeError:
    app.logger.warning("TensorFlow threading already initialized.")

# --------------------------------------------------
# 3. LAZY MODEL LOADING
# Model and preprocessing files load only when needed.
# --------------------------------------------------

model = None
scaler = None
label_encoder = None
feature_columns = None
top_skills = None
categorical_columns = None

model_lock = threading.Lock()


def load_artifacts():

    global model
    global scaler
    global label_encoder
    global feature_columns
    global top_skills
    global categorical_columns

    if model is not None:
        return

    with model_lock:

        # Another request may have loaded the model.
        if model is not None:
            return

        app.logger.info("Loading SalarySense ANN model...")

        model_path = os.path.join(
            BASE_DIR, "SalarySense_ANN.keras"
        )

        scaler_path = os.path.join(
            BASE_DIR, "scaler.pkl"
        )

        encoder_path = os.path.join(
            BASE_DIR, "label_encoder.pkl"
        )

        columns_path = os.path.join(
            BASE_DIR, "columns.pkl"
        )

        skills_path = os.path.join(
            BASE_DIR, "top_skills.pkl"
        )

        categorical_path = os.path.join(
            BASE_DIR, "categorical_columns.pkl"
        )

        required_files = [
            model_path,
            scaler_path,
            encoder_path,
            columns_path,
            skills_path,
            categorical_path
        ]

        for path in required_files:
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"Required file not found: {path}"
                )

        # Load preprocessing artifacts first.
        loaded_scaler = joblib.load(scaler_path)
        loaded_encoder = joblib.load(encoder_path)
        loaded_columns = joblib.load(columns_path)
        loaded_skills = joblib.load(skills_path)
        loaded_categorical = joblib.load(categorical_path)

        # Load trained ANN.
        loaded_model = tf.keras.models.load_model(
            model_path,
            compile=False
        )

        # Verify expected model input dimensions.
        if loaded_model.input_shape[-1] != len(loaded_columns):
            raise ValueError(
                "Model input dimensions do not match columns.pkl"
            )

        # Assign only after everything loads successfully.
        scaler = loaded_scaler
        label_encoder = loaded_encoder
        feature_columns = loaded_columns
        top_skills = loaded_skills
        categorical_columns = loaded_categorical
        model = loaded_model

        app.logger.info("SalarySense ANN loaded successfully.")


# --------------------------------------------------
# 4. WEBPAGE
# --------------------------------------------------

HTML = """
<!DOCTYPE html>
<html>
<head>
    <title>SalarySense AI</title>

    <meta name="viewport"
          content="width=device-width, initial-scale=1">

    <style>
        body {
            background: #10172a;
            color: white;
            font-family: Arial, sans-serif;
            margin: 0;
            padding: 30px 15px;
        }

        .container {
            max-width: 550px;
            margin: auto;
            background: #1e293b;
            padding: 28px;
            border-radius: 15px;
        }

        h1 {
            color: #818cf8;
            text-align: center;
        }

        p {
            color: #cbd5e1;
            text-align: center;
        }

        label {
            display: block;
            margin-top: 17px;
            margin-bottom: 7px;
        }

        input {
            width: 100%;
            padding: 12px;
            box-sizing: border-box;
            border-radius: 7px;
            border: 1px solid #475569;
            background: #0f172a;
            color: white;
        }

        button {
            width: 100%;
            margin-top: 25px;
            padding: 14px;
            border: 0;
            border-radius: 8px;
            background: #6366f1;
            color: white;
            font-size: 16px;
            cursor: pointer;
        }

        button:hover {
            background: #4f46e5;
        }

        .result {
            margin-top: 25px;
            padding: 18px;
            background: #312e81;
            border-radius: 10px;
            text-align: center;
        }

        .error {
            color: #fca5a5;
        }

        small {
            color: #94a3b8;
        }
    </style>
</head>

<body>

<div class="container">

    <h1>SalarySense AI</h1>

    <p>
        AI-powered salary band prediction
        using an Artificial Neural Network
    </p>

    <form method="POST" action="/predict">

        <label>Years of Experience</label>

        <input
            type="number"
            name="experience"
            min="0"
            max="60"
            step="0.5"
            required
        >

        <label>Education</label>

        <input
            type="text"
            name="education"
            placeholder="e.g. Bachelor's degree"
            required
        >

        <label>Professional Role</label>

        <input
            type="text"
            name="role"
            placeholder="e.g. Developer, Data Scientist"
            required
        >

        <label>Country</label>

        <input
            type="text"
            name="country"
            placeholder="e.g. India"
            required
        >

        <label>Programming Languages / Skills</label>

        <input
            type="text"
            name="skills"
            placeholder="Python; Java; C++; SQL"
        >

        <button type="submit">
            Predict Salary Band
        </button>

    </form>

    {% if result %}
    <div class="result">

        <h2>Predicted Salary Band</h2>

        <h1>{{ result }}</h1>

        <p>Model confidence: {{ confidence }}%</p>

    </div>
    {% endif %}

    {% if error %}
    <p class="error">{{ error }}</p>
    {% endif %}

    <p>
        <small>
            Predictions are estimates based on
            the model's training data.
        </small>
    </p>

</div>

</body>
</html>
"""


# --------------------------------------------------
# 5. HOME ROUTE
# --------------------------------------------------

@app.route("/", methods=["GET"])
def home():

    return render_template_string(HTML)


# --------------------------------------------------
# 6. HEALTH CHECK
# --------------------------------------------------

@app.route("/health", methods=["GET"])
def health():

    return {
        "status": "healthy",
        "model": "SalarySense ANN",
        "model_loaded": model is not None
    }, 200


# --------------------------------------------------
# 7. PREDICTION ROUTE
# --------------------------------------------------

@app.route("/predict", methods=["POST"])
def predict():

    try:

        # Load model on first prediction request.
        load_artifacts()

        experience = float(
            request.form["experience"]
        )

        education = request.form["education"].strip()
        role = request.form["role"].strip()
        country = request.form["country"].strip()

        skills_input = request.form.get(
            "skills", ""
        )

        # Validate input.
        if not np.isfinite(experience):
            raise ValueError(
                "Please enter a valid experience value."
            )

        if experience < 0 or experience > 60:
            raise ValueError(
                "Experience must be between 0 and 60 years."
            )

        if not education or not role or not country:
            raise ValueError(
                "Please complete all required fields."
            )

        # ------------------------------------------
        # 7A. CATEGORICAL ENCODING
        # ------------------------------------------

        categorical_input = pd.DataFrame([{
            "Education": education,
            "Role": role,
            "Country": country
        }])

        encoded = pd.get_dummies(
            categorical_input
        )

        encoded = encoded.reindex(
            columns=categorical_columns,
            fill_value=0
        )

        # ------------------------------------------
        # 7B. SKILLS ENCODING
        # ------------------------------------------

        skills = [
            skill.strip()
            for skill in skills_input.split(";")
            if skill.strip()
        ]

        skill_data = {
            "Skill_" + skill: int(skill in skills)
            for skill in top_skills
        }

        skill_encoded = pd.DataFrame(
            [skill_data]
        )

        # ------------------------------------------
        # 7C. EXPERIENCE FEATURE
        # ------------------------------------------

        experience_data = pd.DataFrame({
            "Experience": [experience]
        })

        # ------------------------------------------
        # 7D. COMBINE FEATURES
        # ------------------------------------------

        final_input = pd.concat(
            [
                experience_data,
                encoded,
                skill_encoded
            ],
            axis=1
        )

        final_input = final_input.reindex(
            columns=feature_columns,
            fill_value=0
        )

        # Apply original training scaler.
        final_input[["Experience"]] = scaler.transform(
            final_input[["Experience"]]
        )

        input_array = final_input.to_numpy(
            dtype=np.float32
        )

        # ------------------------------------------
        # 7E. ANN INFERENCE
        # ------------------------------------------

        probabilities = model(
            input_array,
            training=False
        ).numpy()[0]

        predicted_index = int(
            np.argmax(probabilities)
        )

        predicted_band = label_encoder.inverse_transform(
            [predicted_index]
        )[0]

        confidence = round(
            float(probabilities[predicted_index]) * 100,
            2
        )

        app.logger.info(
            "Prediction completed successfully."
        )

        return render_template_string(
            HTML,
            result=predicted_band,
            confidence=confidence
        )

    except ValueError as error:

        return render_template_string(
            HTML,
            error=str(error)
        ), 400

    except Exception as error:

        app.logger.exception(
            "Salary prediction failed."
        )

        return render_template_string(
            HTML,
            error=(
                "Prediction failed. Please try again. "
                "Check application logs for details."
            )
        ), 500


# --------------------------------------------------
# 8. RUN APPLICATION
# --------------------------------------------------

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False
    )
