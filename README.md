# Detecção de Fraude em Cartão de Crédito

Projeto de Data Science para detecção de fraude em transações de cartão de crédito usando a base Kaggle `mlg-ulb/creditcardfraud`.

O objetivo é construir um pipeline completo, reprodutível e orientado a negócio: exploração dos dados, tratamento do forte desbalanceamento, treinamento de modelos, avaliação com métricas adequadas e discussão do impacto operacional de falsos positivos e falsos negativos.

## Contexto de Negócio

Fraude em cartão de crédito é um problema de baixa prevalência e alto impacto. Em bases assim, a maioria das transações é legítima, então um modelo pode ter acurácia muito alta mesmo deixando passar fraudes relevantes.

Por isso, este projeto prioriza:

- Recall para reduzir falsos negativos.
- Precisão para controlar o volume de alertas indevidos.
- Curva Precisão-Recall como análise central em cenário desbalanceado.
- Ajuste de limiar de decisão conforme custo operacional e apetite a risco.

## Base de Dados

A base de dados é baixada via KaggleHub:

```python
import kagglehub

path = kagglehub.dataset_download("mlg-ulb/creditcardfraud")
print("Caminho dos arquivos da base:", path)
```

Segundo a documentação da base no Kaggle, por questões de confidencialidade, as variáveis `V1` a `V28` são componentes principais obtidos por PCA. As variáveis `Time` e `Amount` não passaram por PCA, e `Class` é a variável alvo, em que `1` representa fraude e `0` representa uma transação legítima.

## Pipeline do Projeto

1. Análise Exploratória de Dados
   - Distribuição da variável alvo.
   - Análise de desbalanceamento.
   - Estatísticas descritivas.
   - Distribuição de `Amount`.
   - Correlação entre variáveis.
   - Insights de risco.

2. Pré-processamento
   - Separação treino/teste estratificada.
   - Normalização de `Amount` e `Time`.
   - Estratégias para desbalanceamento com `class_weight` e SMOTE opcional.

3. Modelagem
   - Regressão Logística.
   - Random Forest.
   - Gradient Boosting.

4. Avaliação
   - ROC-AUC.
   - Precisão média.
   - Precisão, recall e F1-score.
   - Matriz de confusão.
   - Curva Precisão-Recall.
   - Ajuste de limiar de decisão.

## Resultados Esperados

As métricas finais devem ser geradas ao executar os notebooks com a base baixada localmente. Em um problema de fraude, a escolha do melhor modelo não deve ser baseada apenas no maior ROC-AUC. A decisão final deve equilibrar recall alto, precisão aceitável e capacidade operacional de investigar alertas.

O notebook `04_model_evaluation.ipynb` foi estruturado para registrar:

- Modelo selecionado.
- Limiar de decisão recomendado.
- Métricas finais.
- Matriz de confusão.
- Interpretação de negócio.

## Estrutura do Repositório

```text
credit-card-fraud-detection/
├── README.md
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_modeling.ipynb
│   └── 04_model_evaluation.ipynb
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── modeling.py
│   └── evaluation.py
├── figures/
├── data/
│   └── dataset_description.md
├── .gitignore
└── requirements.txt
```

## Como Executar

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook
```

Execute os notebooks na seguinte ordem:

1. `01_eda.ipynb`
2. `02_preprocessing.ipynb`
3. `03_modeling.ipynb`
4. `04_model_evaluation.ipynb`

## Considerações de Produção

Em produção, o modelo normalmente pontuaria transações em tempo quase real e enviaria casos de alto risco para uma fila de revisão ou para um fluxo automatizado de bloqueio. O limiar de decisão deve ser calibrado de acordo com o custo de negócio:

- Falso negativo: transação fraudulenta aprovada.
- Falso positivo: transação legítima bloqueada ou enviada para revisão.

O sistema deve incluir monitoramento de desvio de dados, retreinamento periódico, explicabilidade do modelo, logs de auditoria e ciclos de feedback da revisão manual.

## Limitações

- As variáveis são anonimizadas, o que limita a interpretabilidade.
- A base é histórica e pode não representar padrões atuais de fraude.
- Sistemas reais de produção exigem atenção a latência, governança, privacidade e monitoramento adversarial.
- A performance do modelo deve ser validada contra restrições de negócio, não apenas por métricas offline.
