import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import joblib

# Load dataset
data = pd.read_csv("data/spam.csv", encoding="latin-1")

# Keep only required columns
data = data[['v1', 'v2']]
data.columns = ['label', 'message']

# Show first few rows
print(data.head())

# EDA
print(data['label'].value_counts())
sns.countplot(x='label', data=data)
plt.title("Spam vs Ham Distribution")
plt.show()

# Encode labels
le = LabelEncoder()
data['label_num'] = le.fit_transform(data['label'])

# Text vectorization
tfidf = TfidfVectorizer(max_features=3000)
X = tfidf.fit_transform(data['message']).toarray()
y = data['label_num']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LogisticRegression()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluate
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d')
plt.title("Confusion Matrix")
plt.show()

# Save model
joblib.dump(model, "models/spam_model.pkl")
print("Model saved successfully!")
