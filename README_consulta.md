# ⚡ Consulta Rápida: Aula 12 — BiLSTM & Mecanismo de Atenção

Guia compacto contendo implementação de LSTM Bidirecional, Camada de Atenção customizada, gerenciamento de dimensão oculta de tamanho duplo ($2 \times H$), squeeze(-1) de segurança e plotagem de mapas de calor.

---

## 💻 1. Código Pronto (Drop-in)

### A. Camada de Atenção Customizada (`CamadaAtencao`)

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class CamadaAtencao(nn.Module):
    def __init__(self, hidden_dim):
        super(CamadaAtencao, self).__init__()
        # Projeta características da BiLSTM em scores lineares temporais
        self.calculo_score = nn.Linear(hidden_dim, 1)

    def forward(self, lstm_outputs):
        # lstm_outputs shape: [B, T, 2*H] (BiLSTM)
        scores = self.calculo_score(lstm_outputs) # saída: [B, T, 1]

        # Softmax na dimensão temporal (dim=1) gera pesos que somam 1.0
        pesos_atencao = F.softmax(scores, dim=1) # pesos_atencao: [B, T, 1]

        # Ponderação elementar das características
        vetores_ponderados = lstm_outputs * pesos_atencao # [B, T, 2*H]

        # Soma temporal para condensação de contexto
        vetor_contexto = torch.sum(vetores_ponderados, dim=1) # [B, 2*H]
        return vetor_contexto, pesos_atencao
```

### B. Arquitetura da Rede Neural Principal (`ModeloHateSpeechAttention`)

```python
class ModeloHateSpeechAttention(nn.Module):
    def __init__(self, tamanho_vocab, dimensao_embedding=16, dimensao_oculta=32):
        super(ModeloHateSpeechAttention, self).__init__()
        self.embedding = nn.Embedding(tamanho_vocab, dimensao_embedding, padding_idx=0)

        # LSTM Bidirecional (saída dobra para dimensao_oculta * 2 = 64)
        self.lstm = nn.LSTM(dimensao_embedding, dimensao_oculta, batch_first=True, bidirectional=True)

        # Camada de atenção configurada com dimensão dupla (64)
        self.atencao = CamadaAtencao(dimensao_oculta * 2)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(dimensao_oculta * 2, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x shape: [B, T]
        embedded = self.dropout(self.embedding(x))

        lstm_out, _ = self.lstm(embedded) # lstm_out: [B, T, 2*H]

        # Recupera vetor de contexto e matriz de pesos
        vetor_contexto, pesos_atencao = self.atencao(lstm_out)

        out = self.fc(self.dropout(vetor_contexto))
        out = self.sigmoid(out)

        # squeeze(-1) de segurança para impedir destruição de batch unielementar
        return out.squeeze(-1), pesos_atencao
```

### C. Plotagem de Mapa de Calor de Atenção (Interpretabilidade)

```python
import matplotlib.pyplot as plt
import seaborn as sns

def plotar_atencao(frase, pesos_atencao, vocab):
    tokens = frase.lower().split()
    # Converte tensor, joga para CPU e converte para array NumPy
    pesos = pesos_atencao.squeeze().cpu().numpy()[:len(tokens)]
    pesos = pesos / pesos.sum() # Normalização para destaque visual

    plt.figure(figsize=(10, 2))
    sns.heatmap([pesos], xticklabels=tokens, yticklabels=False, annot=True, cmap="YlOrRd", cbar=True)
    plt.title("Pesos de Atenção por Token")
    plt.show()
```

---

## 📐 2. Mapeamento de Dimensões Bidirecionais

Sejam $B$ o lote, $T$ os tokens da frase, e $H$ a dimensão oculta de 32:

- **`lstm_out`:** `[B, T, 64]` (BiLSTM: $2 \times H$)
- **`hidden`:** `[2, B, 32]` (Camada 1 forward e Camada 1 backward)
- **`cell`:** `[2, B, 32]`
- **`pesos_atencao`:** `[B, T, 1]`
- **`vetor_contexto`:** `[B, 64]`
- **`Linear Classifier (fc)`:** entrada `64`, saída `1`

---

## 🛠️ 3. Diagnóstico de Erros Comuns (Aula 12)

- **Erro 1:** Quebra catastrófica do formato de lotes durante inferência de frases unitárias.
  - **Causa:** O programador usou o método `.squeeze()` genérico na saída da rede. Quando o lote de teste contém apenas 1 frase (`batch_size=1`), a predição bruta de formato `[1, 1]` perde ambos os eixos e vira um escalar simples `[]`, invalidando loops que buscam indexações no PyTorch.
  - **Solução:** Utilizar obrigatoriamente `.squeeze(-1)` no retorno da previsão do forward. Isso garante a remoção apenas da última dimensão unitária, mantendo o eixo do lote `[1]` preservado.

- **Erro 2:** Acurácia de treino beirando $99\%$ e de teste estagnada em $83\%$ com perda de teste elevada (`0.87`).
  - **Causa:** Ocorrência de **Overfitting** severo. A complexidade do modelo BiLSTM + Atenção memorizou particularidades locais ruidosas da base HateBR de treino em detrimento de regras gerais.
  - **Solução:** Adotar Early Stopping na época 12 ou 15, ou adicionar regularização de decaimento de pesos L2 no otimizador Adam (`weight_decay=1e-4`).

---

## ⚡ 4. Questões de Prova Prováveis (Respostas Rápidas)

**Q1: O que é a bidirecionalidade na LSTM (BiLSTM) e qual o impacto nas dimensões das camadas subsequentes?**  
_R:_ A BiLSTM processa a sequência síncronamente em duas vias paralelas (direta e reversa). Para cada token $t$, a saída consolidada é a concatenação das saídas de ambas as LSTMs ($h_t = [\vec{h}_t \mathbin{\Vert} \gets{h}_t]$). Isso **duplica a dimensão de canais ocultos** de saída ($2 \times \text{hidden\_dim}$), obrigando a camada totalmente conectada (`fc`) e a de atenção seguintes a aceitarem o formato de entrada de tamanho dobrado.

**Q2: O que é a perda de informação por "gargalo de compressão semântica" e como a Atenção resolve?**  
_R:_ Redes recorrentes tradicionais forçam a compressão semântica de frases de qualquer comprimento em um único vetor estático final (o último hidden state $h_T$), diluindo e perdendo informações distantes. O Mecanismo de Atenção mantém acesso a todos os hidden states intermediários ($h_1, ..., h_T$), calcula scores de importância normalizados probabilisticamente pelo Softmax temporal e forma o **vetor de contexto** como uma média ponderada. Isso permite que termos importantes localizados em qualquer posição do documento tenham acesso direto ao classificador linear final.

**Q3: O que os pesos de atenção normalizados ($\alpha_t$) revelam e como auxiliam na interpretabilidade?**  
_R:_ Revelam a relevância matemática que o modelo atribuiu a cada palavra específica da frase para tomar a decisão de classificação. Plotar esses pesos como mapas de calor (_heatmaps_ com seaborn/matplotlib) fornece explicabilidade visual imediata ao Deep Learning, demonstrando de forma transparente em quais palavras a rede neural focou (ex: termos violentos no discurso de ódio).

---

## 📚 5. Perguntas e Respostas Teóricas (BiLSTM e Atenção)

- **`squeeze(-1)` de segurança:** Garante que a saída final seja `[B]` mesmo se `B=1`.

**Q1: Qual a principal vantagem de uma BiLSTM sobre uma LSTM unidirecional?**  
_R:_ Uma BiLSTM processa a sequência em duas direções: do início para o fim (forward) e do fim para o início (backward). Isso permite que o estado oculto em qualquer ponto do tempo `t` contenha informações tanto do contexto passado quanto do futuro. Isso é especialmente útil em tarefas de PLN onde o significado de uma palavra pode depender das palavras que a seguem.

**Q2: Como o mecanismo de atenção ajuda a melhorar o desempenho de modelos de classificação de texto?**  
_R:_ O mecanismo de atenção permite que o modelo **foque dinamicamente nas palavras mais importantes** da sequência para tomar uma decisão. Em vez de comprimir toda a informação em um único vetor de estado oculto final, a atenção calcula "pesos de importância" para cada palavra. O modelo então cria um vetor de contexto, que é uma soma ponderada dos estados ocultos, dando mais peso às palavras mais relevantes e melhorando a interpretabilidade e o desempenho.

**Q3: Na arquitetura BiLSTM + Attention, por que a camada de atenção recebe uma entrada com dimensão `hidden_dim * 2`?**  
_R:_ Porque a saída da camada BiLSTM (`lstm_out`) para cada passo de tempo `t` é a concatenação do estado oculto da passagem _forward_ e da passagem _backward_. Se a `hidden_dim` da LSTM é `H`, a saída para cada token é de dimensão `2*H`. A camada de atenção deve, portanto, ser capaz de processar essa dimensão combinada para calcular os scores de atenção.

**Q4: O que o mapa de calor de atenção nos diz sobre o funcionamento do modelo?**  
_R:_ O mapa de calor é uma ferramenta de **interpretabilidade** que visualiza os pesos de atenção calculados pelo modelo para uma dada frase. Ele nos mostra quais palavras ou tokens o modelo considerou mais "importantes" (receberam maior peso) para chegar à sua classificação final. Isso ajuda a entender se o modelo está focando em palavras semanticamente relevantes ou se está se baseando em artefatos ou palavras-chave espúrias.
