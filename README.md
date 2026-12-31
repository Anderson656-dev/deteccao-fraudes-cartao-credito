# Detecção de Fraudes em Cartões de Crédito

Projeto de Machine Learning para identificar transações fraudulentas em cartões de crédito. O trabalho compara modelos de classificação em uma base altamente desbalanceada e prioriza as métricas da classe fraude.

## 1. Objetivo e contexto do problema

O objetivo é classificar cada transação como normal (`Class = 0`) ou fraudulenta (`Class = 1`). A base possui **284.807 transações**, das quais **492 são fraudes (0,1727%)** e **284.315 são normais (99,8273%)**.

Esse desbalanceamento torna a acurácia uma métrica insuficiente. Um modelo que classifique todas as transações como normais teria aproximadamente 99,83% de acurácia, mas não identificaria nenhuma fraude.

Por isso, a avaliação dá destaque à classe positiva (fraude):

- **Precisão (Precision):** entre as transações sinalizadas como fraude, quantas realmente são fraudulentas.
- **Recall:** entre as fraudes reais, quantas foram identificadas pelo modelo.
- **F1-score:** média harmônica entre Precisão e Recall.
- **Average Precision (PR-AUC):** resume a curva Precision-Recall e é especialmente informativa em problemas desbalanceados.
- **ROC-AUC e acurácia:** apresentadas como métricas complementares, não como único critério de escolha.

## 2. Fonte e descrição dos dados

O notebook carrega os dados diretamente da URL fornecida no desafio, sem armazenar o CSV no repositório:

<https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv>

As colunas são:

- `Time`: tempo decorrido desde a primeira transação registrada na base.
- `Amount`: valor da transação.
- `V1` a `V28`: variáveis transformadas por PCA para proteger informações originais.
- `Class`: variável-alvo, sendo `0` para transação normal e `1` para fraude.

O arquivo CSV não deve ser enviado ao GitHub. Além de ser obtido diretamente pela URL no notebook, ele ultrapassa o limite de 100 MB por arquivo do GitHub.

## 3. Preparação dos dados

O notebook realiza as seguintes etapas:

1. Carrega a base com `pandas.read_csv` diretamente pela URL.
2. Examina dimensões, tipos de dados, valores ausentes, duplicatas e distribuição de `Class`.
3. Cria `Amount_log` com `numpy.log1p` para transformar a variável `Amount`.
4. Utiliza `Time`, `V1` a `V28` e `Amount_log` como variáveis preditoras.
5. Separa os dados em treino (60%), validação (20%) e teste (20%), com estratificação para preservar a proporção de fraudes.
6. Aplica `StandardScaler` dentro de `Pipeline`, para que o scaler seja ajustado somente nos dados de treino de cada processo de modelagem.

O conjunto de teste permanece separado durante a seleção dos modelos e dos limiares, sendo utilizado apenas na avaliação final.

## 4. Modelos e metodologia de avaliação

Foram avaliados:

- **Regressão Logística**, com `class_weight="balanced"`.
- **Random Forest**, com `class_weight="balanced"`.
- **XGBoost**, com `scale_pos_weight` calculado a partir da distribuição das classes no conjunto de treino.
- **Regressão Logística tunada**, ajustada com `GridSearchCV`.

A busca de hiperparâmetros da Regressão Logística utiliza validação cruzada estratificada em três partes e `Recall` como critério (`scoring="recall"`). Foram testados valores de `C` iguais a `0.1` e `1.0`, combinados com pesos de classe `"balanced"` e `{0: 1, 1: 5}`.

Também foram comparados dois limiares de decisão: **0,50** (padrão) e **0,30**. Reduzir o limiar tende a aumentar o Recall, mas pode aumentar a quantidade de falsos positivos. A seleção do modelo no notebook prioriza Recall e utiliza F1-score e Precisão como critérios secundários.

## 5. Resultados na validação

A tabela abaixo apresenta os quatro candidatos avaliados com limiar **0,30**. Os resultados são os obtidos na execução registrada do notebook.

| Modelo | Acurácia | Precisão (fraude) | Recall (fraude) | F1 (fraude) | ROC-AUC | Average Precision |
|---|---:|---:|---:|---:|---:|---:|
| Regressão Logística | 0,9490 | 0,0301 | **0,9091** | 0,0583 | 0,9749 | 0,6773 |
| Regressão Logística tunada | 0,9489 | 0,0301 | **0,9091** | 0,0583 | 0,9749 | 0,6746 |
| XGBoost | 0,9967 | 0,3267 | 0,8283 | 0,4686 | 0,9743 | 0,7591 |
| Random Forest | **0,9994** | **0,8404** | 0,7980 | **0,8187** | 0,9607 | **0,8098** |

### Comparação dos limiares nos modelos-base

A redução do limiar de 0,50 para 0,30 aumentou o Recall nos três modelos-base, com redução de Precisão:

| Modelo | Limiar | Precisão (fraude) | Recall (fraude) | F1 (fraude) |
|---|---:|---:|---:|---:|
| Regressão Logística | 0,50 | 0,0584 | 0,8990 | 0,1096 |
| Regressão Logística | 0,30 | 0,0301 | 0,9091 | 0,0583 |
| Random Forest | 0,50 | 0,8810 | 0,7475 | 0,8087 |
| Random Forest | 0,30 | 0,8404 | 0,7980 | 0,8187 |
| XGBoost | 0,50 | 0,5195 | 0,8081 | 0,6324 |
| XGBoost | 0,30 | 0,3267 | 0,8283 | 0,4686 |

**Modelo selecionado pela validação:** Regressão Logística, com limiar `0,30`. A Regressão Logística e sua versão tunada empataram nas métricas de Precisão, Recall e F1 exibidas; o notebook selecionou a versão-base conforme a ordenação e os critérios programados.

**Interpretação:** a Regressão Logística foi escolhida por apresentar o maior Recall na validação. Entretanto, sua Precisão é muito baixa, indicando que muitos alertas não correspondem a fraudes reais. O Random Forest apresentou o melhor F1-score e a melhor Precisão, sendo uma alternativa mais equilibrada quando o volume de falsos positivos é uma preocupação importante.

## 6. Avaliação final no conjunto de teste

O modelo selecionado na validação foi avaliado uma única vez no conjunto de teste, mantendo o limiar de decisão em `0,30`.

| Métrica | Resultado no teste |
|---|---:|
| Acurácia | 0,9493 |
| Precisão (fraude) | 0,0303 |
| Recall (fraude) | **0,9184** |
| F1-score (fraude) | 0,0587 |
| ROC-AUC | 0,9725 |
| Average Precision (PR-AUC) | 0,7104 |

### Matriz de confusão

| Classe real / prevista | Prevista normal | Prevista fraude |
|---|---:|---:|
| Normal | 53.985 | 2.879 |
| Fraude | 8 | 90 |

O modelo identificou **90 das 98 fraudes** presentes no conjunto de teste, deixando 8 fraudes sem identificação. Por outro lado, sinalizou 2.879 transações normais como suspeitas. Assim, apesar do Recall de 91,84%, a Precisão de 3,03% mostra que a maior parte dos alertas é falso positivo.

Esse resultado ilustra o compromisso causado pelo limiar de 0,30: aumentar a detecção de fraudes pode elevar o trabalho de investigação de alertas. Em uma aplicação real, o limiar deve considerar a capacidade de análise e os custos de falsos positivos e falsos negativos.

## 7. Explicabilidade: importância por permutação e SHAP

### Importância por permutação

A importância por permutação foi calculada com **Average Precision** como métrica. O procedimento embaralha uma variável de cada vez e mede quanto o desempenho cai. Na execução registrada, as cinco maiores quedas médias foram:

| Variável | Queda média da Average Precision |
|---|---:|
| V10 | 0,094199 |
| V17 | 0,048038 |
| V14 | 0,040174 |
| V12 | 0,020128 |
| V8 | 0,014052 |

V10 foi a variável cuja permutação mais prejudicou a Average Precision nessa amostra, seguida por V17 e V14.

### SHAP global

No resumo global SHAP, as variáveis que apareceram entre as mais influentes foram `V4`, `V10`, `V14`, `V1` e `V12`. O gráfico mostra a direção e a intensidade das contribuições dessas variáveis para a saída do modelo.

### SHAP local

Foi examinada uma transação fraudulenta do conjunto de teste:

- Classe real: `1` (fraude).
- Probabilidade estimada de fraude: `1,0000`.
- Classe prevista com limiar `0,30`: `1` (fraude).
- Índice da transação no conjunto original: `77348`.

No waterfall dessa transação, as maiores contribuições positivas para a saída do modelo foram `V14` (+8,14), `V10` (+7,60), `V17` (+6,43), `V12` (+5,32) e `V16` (+3,46). Esses valores são contribuições na escala de saída explicada pelo modelo, não aumentos em pontos percentuais da probabilidade.

**Limitação de interpretação:** `V1` a `V28` são componentes transformados por PCA. Portanto, não é correto atribuir a eles significados diretos como localização, tipo de compra ou comportamento específico do titular do cartão. SHAP explica a contribuição matemática das variáveis utilizadas pelo modelo, não recupera os atributos originais protegidos pela transformação.

## 8. O que foi desenvolvido além do fluxo básico

- Separação em treino, validação e teste, mantendo o teste isolado da seleção.
- Uso de `Pipeline` para realizar a padronização sem vazamento de dados.
- Comparação de três algoritmos e de suas versões com limiares `0,50` e `0,30`.
- Inclusão de uma Regressão Logística ajustada por `GridSearchCV`.
- Avaliação por matriz de confusão, relatório de classificação, curva ROC e curva Precision-Recall.
- Importância por permutação usando Average Precision.
- Explicabilidade global e local com SHAP.

## 9. Como executar no VS Code

### Requisitos

- Python 3.10 ou superior.
- Extensões **Python** e **Jupyter** da Microsoft no Visual Studio Code.
- Conexão com a internet para carregar o CSV pela URL.

### Windows PowerShell

Na pasta raiz do projeto, execute:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Se o PowerShell bloquear a ativação do ambiente virtual, execute nesta sessão:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Depois:

1. Abra `notebooks/deteccao_fraudes.ipynb` no VS Code.
2. Selecione o kernel do ambiente `.venv`.
3. Execute **Run All** e aguarde todas as células terminarem.
4. Salve o notebook com as saídas, tabelas e gráficos (`Ctrl+S`).

## 10. Publicação no GitHub

Crie um repositório **público** chamado `deteccao-fraudes-cartao-credito`. Na pasta raiz do projeto, configure o repositório remoto e envie os arquivos:

```bash
git init
git add .
git status
git commit -m "Adiciona projeto de deteccao de fraudes"
git branch -M main
git remote add origin https://github.com/SEU-USUARIO/deteccao-fraudes-cartao-credito.git
git push -u origin main
```

Substitua `SEU-USUARIO` pelo seu nome de usuário do GitHub. Antes de confirmar o commit, confira a saída de `git status`: **não envie** o arquivo `creditcard.csv`, a pasta `.venv` ou arquivos temporários. O `.gitignore` do projeto deve manter esses itens fora do repositório.

## 11. Estrutura do projeto

```text
deteccao-fraudes-cartao-credito/
├── notebooks/
│   └── deteccao_fraudes.ipynb
├── README.md
├── requirements.txt
└── .gitignore
```

## 12. Limitações e próximos passos

Este é um projeto educacional de portfólio. O resultado offline não garante desempenho em produção. Uma solução real exigiria, entre outros cuidados:

- validação temporal e monitoramento de mudanças no padrão das fraudes;
- calibração das probabilidades;
- definição do limiar com base no custo de falsos positivos e falsos negativos;
- avaliação da capacidade operacional de investigar alertas;
- proteção de dados e revisão humana das decisões relevantes.

Como próximos experimentos, podem ser avaliados undersampling e oversampling aplicados somente nos dados de treino, outros modelos, novas variáveis temporais e uma busca mais ampla de hiperparâmetros.
