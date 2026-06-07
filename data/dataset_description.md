# Descrição da Base de Dados

Este projeto utiliza a base Kaggle `mlg-ulb/creditcardfraud`, disponível via KaggleHub:

```python
import kagglehub

path = kagglehub.dataset_download("mlg-ulb/creditcardfraud")
print("Caminho dos arquivos da base:", path)
```

## Contexto

A base contém transações de cartão de crédito realizadas por titulares europeus em setembro de 2013. Trata-se de um problema de classificação binária fortemente desbalanceado, em que a classe positiva representa transações fraudulentas.

## Principais Colunas

- `Time`: segundos decorridos entre cada transação e a primeira transação da base.
- `V1` a `V28`: variáveis numéricas anonimizadas obtidas por transformação PCA.
- `Amount`: valor da transação.
- `Class`: variável alvo, em que `1` indica fraude e `0` indica transação legítima.

## Considerações de Modelagem

- A base é fortemente desbalanceada, portanto acurácia não deve ser a métrica principal.
- Recall, precisão, F1-score, ROC-AUC e especialmente a análise Precisão-Recall são mais adequadas para avaliar modelos de detecção de fraude.
- Falsos negativos podem representar perda financeira direta e dano ao cliente, enquanto falsos positivos podem gerar fricção por bloqueio ou revisão de transações legítimas.
- Qualquer uso em produção deve incluir calibração de limiar, monitoramento, retreinamento, auditabilidade e fluxos de revisão humana.
