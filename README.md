# Predição de Sobrecarga e Anomalias em Redes Industriais via Métricas SNMP

Este repositório documenta e implementa a solução de Machine Learning desenvolvida para o **Projeto Integrador III**. O objetivo é prever sobrecargas e anomalias em redes industriais a partir de métricas extraídas via protocolo **SNMP** (Simple Network Management Protocol).

---

## 📌 Contexto e Justificativa

Em indústrias e terminais portuários altamente automatizados, a estabilidade da infraestrutura de rede de comunicação é crítica. Falhas ou gargalos no tráfego SNMP podem atrasar o envio de comandos a robôs, CLPs e sistemas supervisórios, resultando em paradas de linha de produção dispendiosas. 

Este projeto utiliza aprendizado de máquina supervisionado para detectar e classificar anomalias dinamicamente a partir de dados históricos de tráfego de rede coletados em 4 localidades físicas distintas da planta industrial (Locais A, B, C e D).

### 📈 Métricas de Impacto
* **Prevenção de Paradas (Downtime):** Estima-se que a detecção precoce de anomalias reduza o tempo de inatividade de rede em até **40%**, evitando custos elevados de horas de produção perdidas.
* **Agilidade no MTTR (Mean Time to Resolution):** Ao identificar precisamente a classe da anomalia (de `sign_a` a `sign_g`), a equipe de infraestrutura pode atuar de forma direcionada, diminuindo o tempo de resolução do problema.
* **Segurança e SLA:** Aumento da disponibilidade da rede para além de **99.9%**, alinhando-se aos SLAs industriais rígidos.

---

## 📁 Estrutura do Repositório

```text
├── data/
│   ├── raw/
│   │   └── snmp_dataset/           # 4 CSVs brutos (Locais A, B, C, D)
│   └── processed/                  # CSVs gerados após limpeza, filtragem e split
│       ├── snmp_cleaned.csv        # Dataset limpo (sem colunas com variância 0 ou colineares)
│       ├── snmp_scaled.csv         # Dataset limpo com normalização StandardScaler aplicada
│       ├── train.csv               # Divisão de treino (80%)
│       └── test.csv                # Divisão de teste (20%)
├── notebooks/
│   ├── 01_eda.ipynb                # Notebook de Análise Exploratória de Dados
│   └── 02_preprocessing.ipynb      # Notebook de desenvolvimento do pipeline de Pré-processamento
├── outputs/
│   ├── figures/                    # Gráficos de EDA, Matrizes de Confusão, ROC e Feature Importance
│   ├── reports/                    # Relatórios de métricas detalhados por modelo em texto (.txt)
│   ├── label_encoder.pkl           # Objeto serializado para mapear as classes alvo
│   ├── standard_scaler.pkl         # Objeto serializado para normalização das features
│   ├── model_rf.pkl                # Modelo Random Forest treinado e serializado
│   ├── model_xgb.pkl               # Modelo XGBoost treinado e serializado
│   └── comparacao_modelos.csv      # CSV compilando métricas de validação e teste dos modelos
├── src/
│   ├── preprocess.py               # Pipeline modular de pré-processamento via linha de comando
│   └── model.py                    # Pipeline de treinamento, validação e comparação de modelos
├── requirements.txt                # Dependências do projeto (pandas, numpy, scikit-learn, xgboost, etc)
└── README.md                       # Documentação principal da entrega
```

---

## ⚙️ Instalação e Execução

### 1. Requisitos Prévios
Recomenda-se utilizar um ambiente virtual Python (como `venv` ou `conda`) com Python 3.9+.

### 2. Instalar Dependências
```bash
pip install -r requirements.txt
```

### 3. Executar o Pipeline de Pré-processamento
O script `src/preprocess.py` lê os CSVs brutos na pasta de dados, remove features irrelevantes (variância zero ou colinearidade > 0.95), aplica o Label Encoding e o StandardScaler, gera a divisão treino/teste estratificada e salva todos os conjuntos e objetos necessários para a modelagem:
```bash
python src/preprocess.py
```
*(Você pode customizar os caminhos passando argumentos como `--data_dir` e `--output_dir`)*.

### 4. Executar o Treinamento e Comparação dos Modelos
O script `src/model.py` carrega os dados processados e o Label Encoder, realiza a validação cruzada (Stratified 5-Fold) para garantir a estabilidade do Random Forest e do XGBoost, treina-os nos conjuntos completos, avalia a performance no conjunto de teste independente e exporta relatórios de classificação estruturados e gráficos detalhados (matrizes de confusão normalizadas, curvas ROC de 8 classes e importância de features):
```bash
python src/model.py
```

---

## 📊 Pipeline de ML e Resultados

### Métodos e Decisões de Modelagem
* **Tratamento de Desbalanceamento de Classes:** O dataset possui forte desbalanceamento (91.7% da classe `normal`, e as 7 anomalias totalizam os 8.3% restantes). Para evitar viés:
  * O modelo **Random Forest** foi configurado com `class_weight='balanced'`.
  * O modelo **XGBoost** foi treinado aplicando `sample_weight` proporcional à frequência inversa das classes calculada com `compute_sample_weight` da biblioteca Scikit-Learn.
* **Tratamento de Colinearidade:** Foram excluídas as colunas numéricas com variância 0 e removida a feature `ifInBroadcastPkts` devido à correlação forte (>0.99) com `ifInUcastPkts`.

### Resultados Comparados

| Modelo | Acurácia (Teste) | F1-Score Macro (Teste) | F1-Score Weighted (Teste) | Acurácia (CV Folds) | F1-Score Macro (CV) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | **99.98%** | **99.87%** | **99.98%** | **99.96%** | **99.80%** |
| **XGBoost** | **99.94%** | **99.67%** | **99.94%** | **99.96%** | **99.79%** |

Ambos os classificadores alcançaram uma performance excelente em todas as métricas, demonstrando alta estabilidade na validação cruzada. O **Random Forest** obteve ligeira vantagem na generalização geral no conjunto de teste físico.

### Gráficos e Artefatos Gerados
Todos os gráficos abaixo foram salvos na pasta `outputs/figures/`:
1. `matriz_confusao_random_forest.png` e `matriz_confusao_xgboost.png` (Matriz de confusão normalizada por classe).
2. `curva_roc_random_forest.png` e `curva_roc_xgboost.png` (Curva ROC multiclasse com cálculo do AUC por classe).
3. `feature_importance_random_forest.png` e `feature_importance_xgboost.png` (Indica as variáveis que mais influenciaram a classificação do modelo).

---

## 🎬 Apresentação e Relatórios
* **Entrega 1 - Relatório de Escopo (PDF):** Localizado em `anexos/C1_PI3 (2).pdf`.
* **Vídeo de Apresentação:** O link para assistir o vídeo demonstrando o MVP em execução está listado no repositório.
* **Membros do Grupo:** Bernardo Abner e Samuel Lucas.
