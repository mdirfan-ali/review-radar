import pandas as pd, mlflow, joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

df = pd.read_csv("data/reviews.csv")
# X_tr → Training Features
# y_tr → Training Labels
# X_te → Testing Features
# y_te → Testing Labels
X_tr, X_te, y_tr, y_te = train_test_split(df.text, df.label, test_size=0.2, random_state=42)

# print(pd.DataFrame({
#     "Review": X_tr,
#     "Label": y_tr
# }).head())

pipe = Pipeline([("tfidf", TfidfVectorizer(max_features=3000)),
                 ("clf", LogisticRegression(max_iter=1000))])

# with = Context Manager (start task here and clear up on task end)
# At Block End:
# Run save
# Metrics save
# Parameters save
# Run close
with mlflow.start_run():
    # model train
    pipe.fit(X_tr, y_tr)
    # Precision = TP / (TP + FP) | Recall = TP / (TP + FN) | F1 = (2 * Precision * Recall) / (Precision + Recall) or in Confusion Matrix, F1 = 2TP / (2TP + FP + FN)
    report = classification_report(y_te, pipe.predict(X_te), output_dict=True)
    mlflow.log_metric("accuracy", report["accuracy"])
    mlflow.sklearn.log_model(pipe, name="model")
    joblib.dump(pipe, "models/review_clf.pkl")
    print(classification_report(y_te, pipe.predict(X_te)))