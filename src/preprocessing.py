"""Funções de pré-processamento para modelagem de fraude."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


RANDOM_STATE = 42


@dataclass(frozen=True)
class SplitData:
    """Estrutura simples para armazenar os conjuntos de treino e teste."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series


def split_features_target(
    data: pd.DataFrame,
    target: str = "Class",
) -> tuple[pd.DataFrame, pd.Series]:
    """Separa variáveis explicativas e variável alvo."""
    X = data.drop(columns=[target])
    y = data[target]
    return X, y


def make_train_test_split(
    data: pd.DataFrame,
    target: str = "Class",
    test_size: float = 0.2,
    random_state: int = RANDOM_STATE,
) -> SplitData:
    """Cria uma separação treino/teste estratificada.

    A estratificação preserva a proporção de fraudes nos dois conjuntos, algo
    essencial em uma base fortemente desbalanceada.
    """
    X, y = split_features_target(data, target=target)
    # `stratify=y` reduz o risco de um teste com proporção artificial de fraude.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    return SplitData(X_train, X_test, y_train, y_test)


def scale_amount_and_time(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    columns: tuple[str, ...] = ("Amount", "Time"),
) -> tuple[pd.DataFrame, pd.DataFrame, StandardScaler]:
    """Padroniza colunas numéricas usando apenas estatísticas do treino.

    `V1` a `V28` já são transformadas por PCA. Por isso, por padrão, a função
    escala somente `Amount` e `Time`, que permanecem em suas escalas originais.
    """
    scaler = StandardScaler()
    train_scaled = X_train.copy()
    test_scaled = X_test.copy()

    # Evita erro caso alguma coluna opcional não exista em uma versão futura da base.
    existing_columns = [column for column in columns if column in X_train.columns]
    # O scaler é ajustado no treino e apenas aplicado no teste para evitar data leakage.
    train_scaled[existing_columns] = scaler.fit_transform(X_train[existing_columns])
    test_scaled[existing_columns] = scaler.transform(X_test[existing_columns])
    return train_scaled, test_scaled, scaler


def apply_smote(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = RANDOM_STATE,
    sampling_strategy: float = 0.25,
) -> tuple[pd.DataFrame, pd.Series]:
    """Aplica SMOTE somente no conjunto de treino.

    A estratégia padrão reduz o desbalanceamento sem forçar uma proporção 50/50,
    que poderia criar uma distribuição artificial demais para este problema.
    """
    # SMOTE nunca deve ser aplicado antes do split, pois isso vazaria informação ao teste.
    smote = SMOTE(random_state=random_state, sampling_strategy=sampling_strategy)
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
    return pd.DataFrame(X_resampled, columns=X_train.columns), pd.Series(y_resampled, name=y_train.name)
