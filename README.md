# 🐧 PenguinAI — Classificador de espécies de pinguins

Trabalho Final de Machine Learning / Deep Learning — FECAF (Gestão da Tecnologia da Informação).

## Objetivo
Classificar as espécies **Adelie**, **Chinstrap** ou **Gentoo** a partir de quatro medidas numéricas: comprimento e profundidade do bico, comprimento da nadadeira e massa corporal.

## Arquivos do repositório
- `app.py` — interface web Streamlit, responsiva, com formulário e previsão probabilística.
- `train.py` — treinamento reproduzível de três modelos e comparação por validação cruzada.
- `treinamento.ipynb` — notebook para EDA, visualizações e explicações do experimento.
- `data/penguins.csv` — base Palmer Penguins com 344 observações.
- `requirements.txt` — dependências de Python.
- `models/` — modelos e métricas gerados por `python train.py` (não obrigatórios no repositório para o deploy).

## Metodologia
1. Análise exploratória de classes, dados faltantes, distribuições e correlações.
2. Divisão estratificada: 80% treinamento / 20% teste, `random_state=42`.
3. Imputação por mediana e padronização **dentro do pipeline**, evitando vazamento dos dados de teste.
4. Regressão Logística, Random Forest e KNN, com seleção de hiperparâmetros por `GridSearchCV` usando 5 folds estratificados.
5. Escolha do melhor pela **F1 macro média da validação cruzada**, antes de consultar o conjunto de teste.
6. Avaliação final: accuracy, F1 macro, matriz de confusão e relatório por espécie.

Os resultados variam conforme as versões das dependências. Não interprete desempenho perfeito numa única divisão como garantia para novos dados.

## Executar localmente
Requer Python 3.10+.

```bash
python -m pip install -r requirements.txt
python train.py
streamlit run app.py
```

O `app.py` faz treinamento automaticamente na primeira execução, usando o CSV local. A primeira inicialização pode demorar mais devido à busca dos melhores hiperparâmetros.

## Publicar no Streamlit Community Cloud
1. Abra https://share.streamlit.io/ e entre com sua conta GitHub.
2. Escolha o repositório `ryangodoi235-art/PenguinAI`.
3. Selecione branch `main`, arquivo principal `app.py`, e clique em **Deploy**.
4. Aguarde os logs indicarem que a aplicação iniciou. Teste preenchendo as quatro medidas e clicando em **Identificar espécie**.
5. Copie a URL pública do Streamlit e envie ao professor com o notebook/código.

## Fonte dos dados
Palmer Penguins — Horst, Hill e Gorman. Dataset acessível em https://github.com/mwaskom/seaborn-data/blob/master/penguins.csv

## Aviso acadêmico
O sistema faz previsões estatísticas para demonstração educativa; não substitui identificação científica. Os integrantes devem compreender e explicar o pipeline, os hiperparâmetros e as métricas.
