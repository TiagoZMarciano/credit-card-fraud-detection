"""Funções para criação, treino e uso dos modelos."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression


RANDOM_STATE = 42


@dataclass(frozen=True)
class TrainedModel:
    """Representa um modelo treinado junto com seu nome legível."""

    name: str
    estimator: object


def build_models(random_state: int = RANDOM_STATE) -> dict[str, object]:
    """Cria os modelos baseline usados na comparação.

    Os modelos combinam uma abordagem linear interpretável, uma abordagem de
    árvore com pesos de classe e um boosting para capturar padrões não lineares.
    """
    return {
        # `class_weight="balanced"` aumenta o peso da classe rara durante o treino.
        "Logistic Regression": LogisticRegression(
            class_weight="balanced",
            max_iter=1_000,
            random_state=random_state,
            n_jobs=-1,
        ),
        # `balanced_subsample` recalcula pesos por amostra bootstrap em cada árvore.
        "Random Forest": RandomForestClassifier(
            n_estimators=250,
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=-1,
            min_samples_leaf=2,
        ),
        "Gradient Boosting": GradientBoostingClassifier(random_state=random_state),
    }


def train_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    models: dict[str, object] | None = None,
) -> list[TrainedModel]:
    """Treina todos os modelos informados e retorna estimadores nomeados."""
    fitted_models = []
    for name, estimator in (models or build_models()).items():
        # Mantém o loop genérico para facilitar a inclusão de novos modelos.
        estimator.fit(X_train, y_train)
        fitted_models.append(TrainedModel(name=name, estimator=estimator))
    return fitted_models


def predict_proba_positive(estimator: object, X: pd.DataFrame) -> pd.Series:
    """Retorna a probabilidade prevista para a classe positiva, fraude."""
    # As análises de threshold dependem de probabilidades, não apenas da classe prevista.
    if not hasattr(estimator, "predict_proba"):
        raise AttributeError(f"{type(estimator).__name__} does not expose predict_proba.")
    return pd.Series(estimator.predict_proba(X)[:, 1], index=X.index, name="fraud_probability")
