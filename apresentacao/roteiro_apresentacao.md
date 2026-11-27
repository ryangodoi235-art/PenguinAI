# Roteiro de apresentação — PenguinAI

**Abertura (30 s):** apresentar o problema de identificar espécies de pinguins pelas características físicas.

**Dados e EDA (1 min):** dataset Palmer Penguins (344 registros; três espécies). Mostrar frequências, ausências e correlações. Quatro atributos numéricos foram escolhidos como entradas.

**Pipeline (1 min):** explicar divisão 80/20 estratificada, imputação de ausentes por mediana e padronização aplicada dentro de cada treino; isso evita vazamento dos dados de teste.

**Modelos (1 min):** Regressão Logística, Random Forest e KNN; hiperparâmetros procurados em grade com 5 folds, seleção por F1 macro, adequada para equilibrar desempenho entre classes.

**Demonstração (1 min):** abrir app do Streamlit, informar quatro medidas, exibir espécie prevista e probabilidades, depois mostrar comparativo e matriz de confusão.

**Conclusão (30 s):** ressaltar limites das previsões, pequena dimensão do dataset e possível generalização limitada.

## Perguntas possíveis
- Por que três modelos? Para comparar abordagens linear, ensemble de árvores e vizinhos.
- Por que F1 macro? Cada espécie contribui igualmente para a média.
- Por que padronizar? KNN e Regressão Logística são sensíveis à escala.
- Como evitar vazamento? Imputação e padronização são ajustadas apenas dentro de cada fold de treino.
- Por que comparar antes de testar? O teste deve estimar generalização e não orientar a seleção.
