from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

# Load trained model
vectorizer, model = pickle.load(open("model.pkl", "rb"))

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    percentage = None

    if request.method == "POST":
        news = request.form["news"]

        X = vectorizer.transform([news])
        
        # Prediction (0 = fake, 1 = real)
        prediction = model.predict(X)[0]

        # Probability (percentage true)
        prob = model.predict_proba(X)[0][1]  # probability news is REAL
        percentage = round(prob * 100, 2)

        if prediction == 1:
            result = "real"
        else:
            result = "fake"

    return render_template("index.html", result=result, percentage=percentage)

if __name__ == "__main__":
    app.run(debug=True)