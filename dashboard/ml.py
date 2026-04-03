import sys

import pandas as pd
import streamlit as st

try:
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import accuracy_score
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    SKLEARN_AVAILABLE = True
    SKLEARN_IMPORT_ERROR = ""
except Exception:
    SKLEARN_AVAILABLE = False
    SKLEARN_IMPORT_ERROR = str(sys.exc_info()[1])


@st.cache_resource
def train_label_model(df: pd.DataFrame):
    if not SKLEARN_AVAILABLE:
        return None, {}

    features = ["total_produits", "population", "surface_verte", "nombre_parcs", "excedent_brut"]
    needed_cols = features + ["score_int"]
    train_df = df[needed_cols].dropna().copy()

    if train_df.empty or train_df["score_int"].nunique() < 2 or len(train_df) < 40:
        return None, {}

    X = train_df[features]
    y = train_df["score_int"].astype(int)

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                features,
            )
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=300,
                    random_state=42,
                    class_weight="balanced",
                    min_samples_leaf=2,
                ),
            ),
        ]
    )

    metrics = {"n_samples": int(len(train_df))}

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y,
        )
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        metrics["accuracy"] = float(accuracy_score(y_test, y_pred))
    except Exception:
        pipeline.fit(X, y)

    return pipeline, metrics
