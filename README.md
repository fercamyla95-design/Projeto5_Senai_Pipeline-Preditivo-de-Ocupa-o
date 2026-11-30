# Projeto 5 — Pipeline Preditivo de Ocupação

Projeto desenvolvido como atividade prática do curso **Integração de IA com Dados — SENAI**, utilizando Python e técnicas de Machine Learning para prever a ocupação de ambientes a partir de dados de sensores IoT.

## 🎯 Objetivo

Desenvolver um pipeline de Machine Learning capaz de classificar ambientes como ocupados ou desocupados, utilizando informações coletadas por sensores de temperatura, umidade, luminosidade e concentração de CO₂.

O projeto busca explorar, preparar e analisar os dados, treinar diferentes modelos de classificação e comparar seus desempenhos por meio de métricas de avaliação e validação cruzada.

## 📊 Base de dados

Foi utilizado o **Occupancy Detection Dataset**, disponibilizado pelo UCI Machine Learning Repository.

A base contém registros de sensores ambientais e uma variável que identifica a ocupação do ambiente.

**Variáveis utilizadas:**

- `Temperature`: temperatura.
- `Humidity`: umidade.
- `Light`: luminosidade.
- `CO2`: concentração de dióxido de carbono.
- `HumidityRatio`: razão de umidade.
- `Occupancy`: indicação de ocupação do ambiente.

A coluna `date` foi utilizada na análise inicial, mas não foi incluída como variável preditora dos modelos.

**Classificação da variável-alvo:**

- `0`: ambiente desocupado.
- `1`: ambiente ocupado.

O arquivo `datatest.txt` utilizado na análise possui 2.665 registros e 7 colunas originais.

Os dados são obtidos automaticamente pelo notebook a partir do repositório UCI quando necessário. Os arquivos de dados não são incluídos no versionamento do GitHub.

## 🛠️ Tecnologias e bibliotecas

- Python 3.12
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

## ⚙️ Etapas do projeto

### 1. Análise Exploratória dos Dados (EDA)

- Conhecimento da estrutura da base de dados.
- Análise das dimensões, tipos de dados e estatísticas descritivas.
- Verificação da distribuição da variável-alvo.
- Visualização gráfica das variáveis.
- Análise da correlação entre os atributos.

### 2. Limpeza e Tratamento de Dados

- Verificação de valores ausentes.
- Identificação de registros duplicados.
- Investigação de possíveis valores discrepantes (outliers).
- Avaliação da necessidade de tratamento dos dados.

Os três possíveis outliers identificados na variável `Light` foram mantidos, pois apresentavam valores plausíveis no contexto dos dados.

### 3. Engenharia de Recursos (Feature Engineering)

Foi criada uma nova variável:

`indice_calor_umidade = Temperature × Humidity`

Esse atributo derivado foi incorporado ao conjunto de dados para ampliar as informações disponíveis aos modelos.

Trata-se de uma variável construída para o projeto, não de um índice físico oficial.

### 4. Divisão entre Treino e Teste

Os dados foram divididos em:

- 80% para treinamento.
- 20% para teste.

Foi utilizado `random_state=42` e estratificação da variável-alvo (`stratify=y`), preservando a proporção das classes nos dois conjuntos.

### 5. Escalonamento dos Dados

Foi aplicado o `StandardScaler` nas variáveis utilizadas pelo modelo KNN.

O ajuste do escalonador foi realizado somente com os dados de treinamento, e a transformação foi aplicada também ao conjunto de teste, evitando vazamento de informações.

### 6. Treinamento dos Modelos e Ajuste de Hiperparâmetros

Foram utilizados dois algoritmos de classificação:

**K-Nearest Neighbors (KNN)**

Configurações avaliadas:
- K = 3
- K = 5
- K = 7

**Decision Tree (Árvore de Decisão)**

Configurações avaliadas:
- Profundidade máxima = 3
- Profundidade máxima = 5
- Sem limite de profundidade (`None`)

O KNN foi treinado com dados escalonados, enquanto a árvore de decisão utilizou os dados originais.

### 7. Avaliação dos Modelos e Validação Cruzada

Foram utilizadas as seguintes métricas e ferramentas:

- Acurácia no treinamento e no teste.
- Comparação entre os resultados de treino e teste.
- Matrizes de confusão.
- Relatórios de classificação (`classification_report`).
- Validação cruzada com 5 divisões (5-Fold Cross-Validation).
- Média e desvio padrão das acurácias na validação cruzada.

## 📈 Resultados

### Acurácia no conjunto de teste

| Modelo | Acurácia |
|---|---:|
| KNN (K=3) | 98,69% |
| KNN (K=5) | 98,31% |
| KNN (K=7) | 98,12% |
| Decision Tree (profundidade 3) | 97,75% |
| Decision Tree (profundidade 5) | 98,87% |
| Decision Tree (sem limite) | 99,25% |

A árvore de decisão sem limite de profundidade apresentou a maior acurácia no conjunto de teste, classificando corretamente 529 das 533 observações, com apenas 4 erros.

Entretanto, apresentou 100% de acurácia no treinamento, indicando possibilidade de sobreajuste (*overfitting*).

### Validação cruzada — 5 Fold

| Modelo | Acurácia média | Desvio padrão |
|---|---:|---:|
| KNN (K=3) | 98,97% | 0,00409 |
| Decision Tree (profundidade 5) | 98,45% | 0,00674 |
| Decision Tree (sem limite) | 98,59% | 0,00493 |

O KNN com K=3 apresentou a maior acurácia média e o menor desvio padrão entre os três modelos avaliados na validação cruzada.

Esses resultados indicam maior estabilidade desse modelo nas diferentes divisões dos dados de treinamento.

## 🏁 Conclusão

Os experimentos demonstraram que os modelos KNN e Decision Tree apresentaram elevado desempenho na classificação de ambientes ocupados e desocupados.

A árvore de decisão sem limite de profundidade obteve a maior acurácia no conjunto de teste (99,25%). Entretanto, seu desempenho perfeito no treinamento indica possibilidade de sobreajuste.

O KNN com K=3 apresentou o melhor resultado médio na validação cruzada (98,97%), além do menor desvio padrão entre os modelos avaliados.

Dessa forma, a escolha do modelo deve considerar não apenas a maior acurácia obtida no teste, mas também sua estabilidade e capacidade de generalização.

**Limitação metodológica:** Durante o desenvolvimento, o conjunto de teste foi utilizado em comparações entre diferentes configurações de hiperparâmetros. Essa prática pode influenciar a escolha do modelo final. Para trabalhos futuros, recomenda-se utilizar uma estratégia de validação independente para a seleção dos hiperparâmetros, mantendo o conjunto de teste reservado para a avaliação final.

## 📁 Estrutura do projeto

```text
Projeto 5/
│
├── data/
│   ├── raw/
│   └── occupancy_data.zip
│
├── notebooks/
│   └── projeto5.ipynb
│
├── .gitignore
├── README.md
└── requirements.txt
```

Os arquivos de dados são armazenados localmente e ignorados pelo Git, evitando o versionamento de arquivos desnecessários.

## ▶️ Como executar o projeto

**1. Clone o repositório:**

```bash
git clone URL_DO_REPOSITORIO
```

**2. Acesse a pasta do projeto:**

```bash
cd Projeto5
```

**3. Crie um ambiente virtual:**

```bash
python3 -m venv .venv
```

**4. Ative o ambiente virtual:**

Linux:

```bash
source .venv/bin/activate
```

**5. Instale as dependências:**

```bash
pip install -r requirements.txt
```

**6. Inicie o Jupyter Notebook:**

```bash
jupyter notebook
```

**7. Abra o arquivo:**

`notebooks/projeto5.ipynb`

Execute as células do notebook em ordem. O carregamento da base de dados é realizado pelo próprio notebook.
## 🎥 Vídeo de apresentação

Neste vídeo, apresento o desenvolvimento do Projeto 5 — Pipeline Preditivo de Ocupação, demonstrando as etapas realizadas, os modelos de Machine Learning utilizados, os resultados obtidos e as principais conclusões.

**Assista à apresentação:** 'Projeto_05.mp4' - https://drive.google.com/file/d/1KtDH0FTJmGSkkTWoxbAFzYWv42EAgeCj/view?usp=drive_link 

## 🎓 Desenvolvimento

Projeto acadêmico desenvolvido como parte do curso **Integração de IA com Dados — SENAI**.

O trabalho foi desenvolvido de forma prática, envolvendo análise de dados, preparação de variáveis, treinamento de modelos, avaliação de desempenho e interpretação dos resultados.
