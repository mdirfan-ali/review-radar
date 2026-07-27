import pandas as pd

raw = pd.read_csv("data/Womens Clothing E-Commerce Reviews.csv")

df = raw[["Review Text", "Rating"]].dropna()
df = df.rename(columns={"Review Text": "text"})

# Rating → label: 4-5 = positive, 1-2 = negative, 3 ignored (exclude neutral)
df = df[df.Rating != 3]
df["label"] = df.Rating.apply(lambda r: "positive" if r >= 4 else "negative")

pos = df[df.label == "positive"].sample(250, random_state=42)
neg = df[df.label == "negative"].sample(250, random_state=42)
out = pd.concat([pos, neg]).sample(frac=1, random_state=42)

out[["text", "label"]].to_csv("data/reviews.csv", index=False)
print(out.label.value_counts())
