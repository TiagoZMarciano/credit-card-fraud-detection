"""Funções de carga e sumarização da base de fraude de cartão."""

from __future__ import annotations

from pathlib import Path

import kagglehub
import pandas as pd


DATASET_HANDLE = "mlg-ulb/creditcardfraud"


def download_dataset(dataset_handle: str = DATASET_HANDLE) -> Path:
    """Baixa a versão mais recente da base no KaggleHub.

    Retorna o caminho local onde o KaggleHub armazenou os arquivos baixados.
    """
    dataset_path = kagglehub.dataset_download(dataset_handle)
    return Path(dataset_path)


def load_credit_card_data(dataset_dir: str | Path | None = None) -> pd.DataFrame:
    """Carrega o arquivo `creditcard.csv` em um DataFrame pandas.

    Quando `dataset_dir` não é informado, a função baixa a base via KaggleHub.
    Isso mantém os notebooks reprodutíveis sem versionar o CSV no repositório.
    """
    # Usa uma pasta informada manualmente ou baixa a base automaticamente.
    path = Path(dataset_dir) if dataset_dir else download_dataset()
    csv_path = path / "creditcard.csv"

    # Falha explicitamente caso o arquivo esperado não exista no caminho retornado.
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Could not find creditcard.csv at {csv_path}. "
            "Check the KaggleHub download path."
        )

    return pd.read_csv(csv_path)


def summarize_target(data: pd.DataFrame, target: str = "Class") -> pd.DataFrame:
    """Resume a distribuição da variável alvo em contagem e percentual."""
    # Ordena por classe para facilitar a leitura: 0 = legítima, 1 = fraude.
    summary = (
        data[target]
        .value_counts()
        .rename_axis(target)
        .reset_index(name="count")
        .sort_values(target)
    )
    summary["percentage"] = summary["count"] / summary["count"].sum()
    return summary
