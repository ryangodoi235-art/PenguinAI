"""Treinamento reprodutível do PenguinAI. Execute python train.py."""
from pathlib import Path
import json
import pandas as pd
import joblib
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

ROOT = Path(__file__).resolve().parent
DATA_URL = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/penguins.csv"
FEATURES = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
NAMES = {"regressao_logistica": "Regressão Logística", "random_forest": "Random Forest", "knn": "KNN"}

def load_data():
    local = ROOT / "data" / "penguins.csv"
    return pd.read_csv(local if local.exists() else DATA_URL)

def fit_and_evaluate():
    df = load_data()
    X, y = df[FEATURES], df["species"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=.2, random_state=42, stratify=y
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    models = {
        "regressao_logistica": (LogisticRegression(max_iter=2000), {"model__C": [.1, 1, 10]}),
        "random_forest": (RandomForestClassifier(random_state=42), {"model__n_estimators": [100, 200], "model__max_depth": [None, 5, 10]}),
        "knn": (KNeighborsClassifier(), {"model__n_neighbors": [3, 5, 7, 9], "model__weights": ["uniform", "distance"]})
    }
    result = []
    fitted = {}
    for name, (est, parameters) in models.items():
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", est)
        ])
        grid = GridSearchCV(pipe, parameters, cv=cv, scoring="f1_macro", n_jobs=-1)
        grid.fit(X_train, y_train)
        fitted[name] = grid.best_estimator_
        result.append({
            "id": name, "modelo": NAMES[name], "f1_macro_cv": float(grid.best_score_),
            "melhores_parametros": grid.best_params_
        })
    result.sort(key=lambda x: x["f1_macro_cv"], reverse=True)
    best = result[0]
    model = fitted[best["id"]]
    predictions = model.predict(X_test)
    metrics = {
        "amostras": int(len(df)),
        "classes": {str(k): int(v) for k, v in df["species"].value_counts().items()},
        "missing": {str(k): int(v) for k, v in df.isna().sum().items()},
        "features": FEATURES, "split": "80/20 estratificado, random_state=42",
        "n_treino": int(len(X_train)), "n_teste": int(len(X_test)),
        "resultados_cv": result, "modelo_escolhido": best,
        "teste": {
            "accuracy": float(accuracy_score(y_test, predictions)),
            "f1_macro": float(f1_score(y_test, predictions, average="macro")),
            "matriz_confusao": confusion_matrix(y_test, predictions, labels=model.classes_).tolist(),
            "classes": list(model.classes_),
            "relatorio": classification_report(y_test, predictions, output_dict=True)
        }
    }
    return model, metrics, df

if __name__ == "__main__":
    model, metrics, df = fit_and_evaluate()
    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "data").mkdir(exist_ok=True)
    joblib.dump(model, ROOT / "models" / "melhor_modelo.joblib")
    (ROOT / "models" / "metricas.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    df.to_csv(ROOT / "data" / "penguins.csv", index=False)
    print(json.dumps({"vencedor": metrics["modelo_escolhido"], "teste": metrics["teste"]["accuracy"]}, ensure_ascii=False, indent=2))
