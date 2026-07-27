from app.services.ml_model import classify
from app.services.dl_sentiment import dl_sentiment

review = "The product quality is amazing. I really loved it."

print("Review:", review)
print("Sklearn :", classify(review))
print("DistilBERT :", dl_sentiment(review))