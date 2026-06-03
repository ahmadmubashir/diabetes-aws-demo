from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
import joblib

X, y = load_breast_cancer(return_X_y=True)

model = LogisticRegression(max_iter=5000)
model.fit(X, y)

joblib.dump(model, "model.pkl")

print("Model saved")