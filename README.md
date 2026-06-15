# Aula 12 — BiLSTM + Atenção para Discurso de Ódio (HateBR)

## Objetivo da aula

Implementar uma arquitetura avançada combinando **LSTM Bidirecional (BiLSTM)** e **Mecanismo de Atenção** para classificar discurso de ódio em português, treinando com o dataset real **HateBR** e visualizando pesos de atenção em heatmaps.

## Conteúdo do repositório

| Arquivo | Descrição |
|---------|-----------|
| `aula12.ipynb` | Notebook principal: BiLSTM, atenção, treinamento e visualização |
| `HateBR.csv` | Dataset com ~7.000 comentários do Instagram rotulados |

## O que foi aprendido

- Carga e pré-processamento do dataset **HateBR**
- **LSTM bidirecional** e duplicação de dimensões ocultas (`2 × hidden_dim`)
- Implementação de **camada de atenção** customizada (scores → Softmax → vetor de contexto)
- Eliminação do gargalo de compressão do último hidden state
- **Interpretabilidade** com heatmaps de atenção (`matplotlib`, `seaborn`)
- Detecção de **overfitting** comparando métricas de treino e teste
- Otimizações: `pin_memory=True`, batch maior, learning rate reduzido

## Dependências

```bash
pip install torch pandas numpy scikit-learn matplotlib seaborn
```

## Como executar

1. Certifique-se de que `HateBR.csv` está na mesma pasta do notebook.
2. Abra `aula12.ipynb` e execute as células em ordem.
3. O treinamento em CPU pode levar alguns minutos; GPU acelera significativamente.

## Material complementar

Consulte `README_consulta.md` para teoria matemática da atenção, análise de overfitting e questões de prova.
