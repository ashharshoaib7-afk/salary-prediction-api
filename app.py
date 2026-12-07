
import os
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from flask import Flask, request, render_template_string

app = Flask(__name__)

# Load trained model and preprocessing files
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model = tf.keras.models.load_model(
    os.path.join(BASE_DIR, "SalarySense_ANN.keras")
)

scaler = joblib.load(os.path.join(BASE_DIR, "scaler.pkl"))
label_encoder = joblib.load(
    os.path.join(BASE_DIR, "label_encoder.pkl")
)

feature_columns = joblib.load(
    os.path.join(BASE_DIR, "columns.pkl")
)

top_skills = joblib.load(
    os.path.join(BASE_DIR, "top_skills.pkl")
)

categorical_columns = joblib.load(
    os.path.join(BASE_DIR, "categorical_columns.pkl")
)


HTML = """
<!DOCTYPE html>
<html>
<head>
    <title>SalarySense AI</title>
    <meta name="viewport" content="width=device-width, initial-scale=1">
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
        h1 { color: #818cf8; text-align: center; }
        p { color: #cbd5e1; text-align: center; }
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
        .result {
            margin-top: 25px;
            padding: 18px;
            background: #312e81;
            border-radius: 10px;
            text-align: center;
        }
        .error { color: #fca5a5; }
        small { color: #94a3b8; }
    </style>
</head>
<body>
<div class="container">
    <h1>SalarySense AI</h1>
    <p>AI-powered salary band prediction using an Artificial Neural Network</p>

    <form method="POST" action="/predict">

        <label>Years of Experience</label>
        <input type="number" name="experience"
               min="0" max="60" step="0.5" required>

        <label>Education</label>
        <input type="text" name="education"
               placeholder="e.g. Bachelor's degree" required>

        <label>Professional Role</label>
        <input type="text" name="role"
               placeholder="e.g. Developer, Data Scientist" required>

        <label>Country</label>
        <input type="text" name="country"
               placeholder="e.g. India" required>

        <label>Programming Languages / Skills</label>
        <input type="text" name="skills"
               placeholder="Python; Java; C++; SQL">

        <button type="submit">Predict Salary Band</button>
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

    <p><small>Predictions are estimates based on the model's training data.</small></p>
</div>
</body>
</html>
"""


@app.route("/", methods=["GET"])
def home():
    return render_template_string(HTML)


@app.route("/health", methods=["GET"])
def health():
    return {"status": "healthy", "model": "SalarySense ANN"}


@app.route("/predict", methods=["POST"])
def predict():
    try:
        experience = float(request.form["experience"])
        education = request.form["education"].strip()
        role = request.form["role"].strip()
        country = request.form["country"].strip()
        skills_input = request.form.get("skills", "")

        if experience < 0 or experience > 60:
            raise ValueError("Experience must be between 0 and 60 years.")

        if not education or not role or not country:
            raise ValueError("Please complete all required fields.")

        # Prepare categorical input
        categorical_input = pd.DataFrame([{
            "Education": education,
            "Role": role,
            "Country": country
        }])

        encoded = pd.get_dummies(categorical_input)

        encoded = encoded.reindex(
            columns=categorical_columns,
            fill_value=0
        )

        # Prepare programming skills
        skills = [
            skill.strip()
            for skill in skills_input.split(";")
            if skill.strip()
        ]

        skill_data = {
            "Skill_" + skill: int(skill in skills)
            for skill in top_skills
        }

        skill_encoded = pd.DataFrame([skill_data])

        # Combine all features
        experience_data = pd.DataFrame({
            "Experience": [experience]
        })

        final_input = pd.concat(
            [experience_data, encoded, skill_encoded],
            axis=1
        )

        # Match the exact training feature order
        final_input = final_input.reindex(
            columns=feature_columns,
            fill_value=0
        )

        # Apply the original scaler
        final_input[["Experience"]] = scaler.transform(
            final_input[["Experience"]]
        )

        final_input = final_input.astype("float32")

        # ANN prediction
        probabilities = model.predict(
            final_input, verbose=0
        )[0]

        predicted_index = int(np.argmax(probabilities))

        predicted_band = label_encoder.inverse_transform(
            [predicted_index]
        )[0]

        confidence = round(
            float(probabilities[predicted_index]) * 100, 2
        )

        return render_template_string(
            HTML,
            result=predicted_band,
            confidence=confidence
        )

    except ValueError as error:
        return render_template_string(
            HTML, error=str(error)
        ), 400

    except Exception:
        app.logger.exception("Prediction failed")
        return render_template_string(
            HTML,
            error="Prediction failed. Please check your inputs."
        ), 500


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000))
    )
