import joblib

_model = joblib.load("models/review_clf.pkl")

def classify(text: str):
    return _model.predict([text])[0]