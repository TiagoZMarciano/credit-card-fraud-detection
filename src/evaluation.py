"""Funções de avaliação focadas em bases desbalanceadas de fraude."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def scores_at_threshold(
    y_true: pd.Series,
    y_proba: pd.Series | np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Calcula métricas de classificação para um limiar específico.

    Em fraude, o limiar de decisão é uma escolha de negócio: reduzi-lo tende a
    aumentar recall, mas também pode elevar falsos positivos.
    """
    # Converte probabilidades em classes usando o threshold escolhido.
    y_pred = (np.asarray(y_proba) >= threshold).astype(int)
    return {
        "threshold": threshold,
        "roc_auc": roc_auc_score(y_true, y_proba),
        "average_precision": average_precision_score(y_true, y_proba),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }


def evaluate_models(
    trained_models: list,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Avalia modelos treinados e retorna uma tabela ordenada de métricas."""
    rows = []
    for trained_model in trained_models:
        # Usa a probabilidade de fraude para calcular ROC-AUC e Average Precision.
        y_proba = trained_model.estimator.predict_proba(X_test)[:, 1]
        rows.append({"model": trained_model.name, **scores_at_threshold(y_test, y_proba, threshold)})
    # Average Precision é priorizada por ser mais informativa em bases desbalanceadas.
    return pd.DataFrame(rows).sort_values(["average_precision", "recall"], ascending=False)


def threshold_report(
    y_true: pd.Series,
    y_proba: pd.Series | np.ndarray,
    thresholds: list[float] | None = None,
) -> pd.DataFrame:
    """Compara precisão, recall e F1 em diferentes limiares de decisão."""
    rows = []
    # Valores menores que 0.5 ajudam a observar o ganho de recall em fraude.
    for threshold in thresholds or [0.1, 0.2, 0.3, 0.4, 0.5]:
        rows.append(scores_at_threshold(y_true, y_proba, threshold))
    return pd.DataFrame(rows)


def confusion_matrix_at_threshold(
    y_true: pd.Series,
    y_proba: pd.Series | np.ndarray,
    threshold: float = 0.5,
) -> np.ndarray:
    """Gera a matriz de confusão para o limiar selecionado."""
    # A matriz explicita falsos negativos e falsos positivos, fundamentais no negócio.
    y_pred = (np.asarray(y_proba) >= threshold).astype(int)
    return confusion_matrix(y_true, y_pred)


def precision_recall_points(
    y_true: pd.Series,
    y_proba: pd.Series | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Retorna pontos de precisão, recall e limiar para plotar a curva PR."""
    return precision_recall_curve(y_true, y_proba)
