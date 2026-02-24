import mlflow
import mlflow.sklearn
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib

# Load data
x, y = load_iris(return_X_y=True)
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2)

# Start MLflow experiment
with mlflow.start_run():
  model = LogisticRegression(max_iter=300)
  model.fit(x_train, y_train)

  prediction = model.predict(x_test)
  acc = accuracy_score(y_test, prediction)

  # Log parameters & metrics
  mlflow.log_param("max_iter", 300)
  mlflow.log_metric("accurancy", acc)

  # Log model
  mlflow.sklearn.log_model(model, "model")

  print("Accuracy:", acc)

  joblib.dump(model, "model.pkl")
  print("Model saved successfully")