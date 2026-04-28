from flask import Flask, render_template, request
import joblib
import numpy as np
import os
import io
import matplotlib.pyplot as plt

app = Flask(__name__, template_folder="templates")

# -------------------------------
# LOAD MODEL
# -------------------------------
if not os.path.exists("model.pkl"):
    raise FileNotFoundError("Run main.py first to create model.pkl")

model = joblib.load("model.pkl")

# -------------------------------
# HOME PAGE
# -------------------------------
@app.route('/')
def home():
    return render_template("index.html")

# -------------------------------
# PREDICTION
# -------------------------------
@app.route('/predict', methods=['POST'])
def predict():
    try:
        features = [float(x) for x in request.form.values()]
        final = np.array(features).reshape(1, -1)

        prediction = model.predict(final)

        result = "Disease Detected" if prediction[0] == 1 else "No Disease"

        if prediction[0] == 1:
            info = "High risk of heart disease. Please consult a doctor."
        else:
            info = "Low risk. Maintain a healthy lifestyle."

        return render_template("result.html", prediction=result, info=info)

    except Exception as e:
        return f"Error: {e}"

# -------------------------------
# ANALYSIS PAGE
# -------------------------------
@app.route('/analysis')
def analysis():
    return render_template("analysis.html")

# -------------------------------
# GRAPH ROUTES (DYNAMIC)
# -------------------------------
@app.route('/accuracy_graph')
def accuracy_graph():
    models = ['LR', 'RF', 'SVM']
    values = [0.88, 0.88, 0.66]

    plt.figure()
    plt.bar(models, values)
    plt.title("Accuracy Comparison")

    img = io.BytesIO()
    plt.savefig(img, format='png')
    img.seek(0)
    plt.close()

    return app.response_class(img.getvalue(), mimetype='image/png')


@app.route('/train_test_graph')
def train_test_graph():
    train = [0.84, 1.0, 0.66]
    test = [0.88, 0.88, 0.66]
    models = ['LR', 'RF', 'SVM']

    x = range(len(models))

    plt.figure()
    plt.bar(x, train, width=0.4, label='Train')
    plt.bar([i + 0.4 for i in x], test, width=0.4, label='Test')
    plt.xticks([i + 0.2 for i in x], models)
    plt.title("Train vs Test Accuracy")
    plt.legend()

    img = io.BytesIO()
    plt.savefig(img, format='png')
    img.seek(0)
    plt.close()

    return app.response_class(img.getvalue(), mimetype='image/png')


@app.route('/confusion_graph')
def confusion_graph():
    cm = np.array([[20, 5], [3, 22]])

    plt.figure()
    plt.imshow(cm)
    plt.title("Confusion Matrix")

    img = io.BytesIO()
    plt.savefig(img, format='png')
    img.seek(0)
    plt.close()

    return app.response_class(img.getvalue(), mimetype='image/png')

# -------------------------------
# RUN
# -------------------------------
if __name__ == "__main__":
    app.run(debug=True, port=3000)