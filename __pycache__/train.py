from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, classification_report
import joblib
import mlflow
import mlflow.sklearn 

# Set MLflow tracking URI to local directory 
mlflow.set_tracking_uri("file:./mlruns")

# set experiment 
mlflow.set_experiment("Breast Cancer Classification")

# mlflow
with mlflow.start_run(run_name="RandomForest_Baseline"):
    data = load_breast_cancer()
    X = data.data
    y = data.target
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size = 0.2, random_state=42
        )

    n_estimators = 100
    random_state = 42
    max_depth = None
    min_samples_split = 2

    mlflow.log_param("n_estimators", n_estimators)
    mlflow.log_param("random_state", random_state)
    mlflow.log_param("max_depth", max_depth)
    mlflow.log_param("min_samples_split", min_samples_split)
    mlflow.log_param("test_size", 0.2)

    model = RandomForestClassifier(
        n_estimators = n_estimators,
        random_state=random_state, 
        max_depth = max_depth, 
        min_samples_split = min_samples_split
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)

    mlflow.log_metric("accuracy", accuracy)
    mlflow.log_metric("f1_score", f1)
    mlflow.log_metric("precision", precision)
    mlflow.log_metric("recall", recall)

    print(f"Model accuracy: {accuracy}")
    print(f"Model F1_Score: {f1}")
    print(f"Model Precision: {precision}")
    print(f"Model Recall: {recall}")
    print(classification_report(y_test, y_pred))

    joblib.dump(model, "model.joblib")
    print("Model trained and saved successfully!")

    mlflow.log_artifact("model.joblib")
    print("Model artifact logged to MLflow")

    mlflow.sklearn.log_model(model, "model", registered_model_name="breast_cancer_classifier")
    print("Model logged to MLflow with registered model name 'breast_cancer_classifier'")

    mlflow.log_param("dataset", "Breast Cancer Wisconsin (Diagnostic) Dataset")
    mlflow.log_param("n_features", X.shape[1])
    mlflow.log_param("n_samples", X.shape[0])
    mlflow.log_param("n_train_samples", X_train.shape[0])
    mlflow.log_param("n_test_samples", X_test.shape[0])

print("\n MLflow run completed successfully!")