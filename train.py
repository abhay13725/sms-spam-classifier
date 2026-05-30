import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

df = pd.read_csv("spam.csv", sep='\t', names=["label", "message"])

print(df["label"].head())

df["label"] = df["label"].map({"ham": 0, "spam": 1})

print()
print(df["label"].head())

print()
print(df["message"].head())

vectorizer = TfidfVectorizer()

X = vectorizer.fit_transform(df["message"])

print(X.shape)

y = df["label"]
print(y.head())

X_train, X_test, y_train, y_test = train_test_split(
    X, 
    y,
    train_size=0.8,
    random_state=42
)

print(X_train.shape)
print(X_test.shape)

model = MultinomialNB()

model.fit(X_train, y_train)
print("Model Trained Successfully")

predictions = model.predict(X_test)

print(predictions[:10])

print("Predictions:")
print(predictions[:20])

print()

print("Actual:")
print(y_test[:20].values)

accuracy = accuracy_score(y_test, predictions)
print("Accuracy =", accuracy)

import numpy as np

print(np.unique(predictions, return_counts=True))

message = ["Congratulations! You won ₹50000"]

message_vector = vectorizer.transform(message)

prediction = model.predict(message_vector)

print(prediction)

if prediction[0] == 1:
    print("Spam")
else:
    print("Not Spam")