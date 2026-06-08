"""Remove informações locais dos outputs dos notebooks antes do commit."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = PROJECT_ROOT / "notebooks"

LOCAL_PATH_PATTERNS = [
    # Caminhos Windows, como C:\Users\PC\.cache\...
    re.compile(r"[A-Za-z]:\\\\[^\\n\\r\\t\"]+"),
    # Caminhos POSIX comuns em ambientes locais.
    re.compile(r"/home/[^\\n\\r\\t\"]+"),
    re.compile(r"/Users/[^\\n\\r\\t\"]+"),
]

NOISY_OUTPUT_PATTERNS = (
    "Downloading to ",
    "Extracting files",
)


def sanitize_text(text: str) -> str:
    """Substitui caminhos locais por um marcador genérico."""
    sanitized = text
    for pattern in LOCAL_PATH_PATTERNS:
        sanitized = pattern.sub("<local_path>", sanitized)
    return sanitized


def sanitize_value(value: Any) -> Any:
    """Sanitiza recursivamente strings dentro de listas e dicionários."""
    if isinstance(value, str):
        return sanitize_text(value)
    if isinstance(value, list):
        return [sanitize_value(item) for item in value]
    if isinstance(value, dict):
        return {key: sanitize_value(item) for key, item in value.items()}
    return value


def should_drop_output(output: dict[str, Any]) -> bool:
    """Remove outputs ruidosos de download que podem conter caminhos locais."""
    text = output.get("text", "")
    if isinstance(text, list):
        text = "".join(text)
    return any(pattern in text for pattern in NOISY_OUTPUT_PATTERNS)


def sanitize_notebook(path: Path) -> None:
    """Sanitiza um notebook preservando resultados úteis, tabelas e gráficos."""
    notebook = json.loads(path.read_text(encoding="utf-8"))

    for cell in notebook.get("cells", []):
        if cell.get("cell_type") != "code":
            continue

        outputs = cell.get("outputs", [])
        cleaned_outputs = []
        for output in outputs:
            if should_drop_output(output):
                continue
            cleaned_outputs.append(sanitize_value(output))

        cell["outputs"] = cleaned_outputs

    path.write_text(
        json.dumps(notebook, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    """Sanitiza todos os notebooks do diretório `notebooks/`."""
    for notebook_path in sorted(NOTEBOOK_DIR.glob("*.ipynb")):
        sanitize_notebook(notebook_path)
        print(f"Sanitized {notebook_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
