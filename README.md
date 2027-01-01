# Detecção de fraudes em cartões de crédito

**Vale a pena revisar mais cinco transações para encontrar quatro fraudes?** Foi o que aconteceu no teste quando reduzi o limiar do Random Forest de 0,50 para 0,30. O modelo identificou **72 das 95 fraudes**, gerou **5 falsos alarmes** e deixou **23 fraudes** sem alerta.

[Ver o notebook executado, com tabelas, curvas e explicações](deteccao_fraude.ipynb)

## Por que a acurácia engana

Das 284.807 transações da [base disponibilizada pelo TensorFlow](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv), apenas 492 são fraudes (0,1727%). Uma regra que libera todas as transações acerta 99,8273% das vezes e deixa passar todas as fraudes.

Por isso, avaliei a classe de fraude (`Class = 1`). O **recall** mede a parcela das fraudes encontradas. A **precisão** mede quantos alertas correspondem a fraudes reais. O **F1** é a média harmônica dessas duas métricas.

## Como escolhi o modelo e o limiar

Imaginei uma equipe de revisão que aceita, em média, até um falso alarme a cada cinco alertas. Usei **80% de precisão mínima na validação** como hipótese didática. Entre as opções que atingiram essa marca, escolhi a de maior recall. Uma operação real teria de definir a meta com base nos custos dos erros e na capacidade da equipe.

Na validação, o Random Forest com limiar 0,30 encontrou 81 das 94 fraudes e gerou 10 falsos alarmes. Com limiar 0,50, encontrou 79 fraudes e gerou 7 falsos alarmes. Os dois limiares atenderam à meta. O de **0,30** teve maior recall. Mantive essa escolha ao abrir o conjunto de teste.

## Resultados no teste

As 56.746 transações de teste incluem 95 fraudes. As quatro primeiras linhas comparam os modelos sob o mesmo limiar. A última mostra a configuração selecionada na validação.

| Modelo | Limiar | Recall | Precisão | F1 | Fraudes encontradas | Falsos alarmes |
|---|---:|---:|---:|---:|---:|---:|
| Regressão logística | 0,50 | 58,95% | 86,15% | 70,00% | 56 | 9 |
| Logística balanceada | 0,50 | 87,37% | 4,98% | 9,43% | 83 | 1.583 |
| Random Forest | 0,50 | 71,58% | 94,44% | 81,44% | 68 | 4 |
| XGBoost | 0,50 | 80,00% | 63,87% | 71,03% | 76 | 43 |
| **Random Forest** | **0,30** | **75,79%** | **93,51%** | **83,72%** | **72** | **5** |

A logística balanceada encontrou 11 fraudes a mais que a configuração escolhida. Para isso, gerou 1.666 alertas, dos quais 1.583 eram transações normais. Esse volume ajuda a entender o efeito de escolher pelo recall isoladamente.

![Curvas ROC e precisão–recall dos quatro modelos, com o ponto de decisão do Random Forest em destaque](figuras/curvas.png)

O XGBoost obteve a maior área sob a curva ROC (0,9716). Na curva de precisão–recall, o Random Forest teve precisão média (AP) de 0,8118 e o XGBoost de 0,8087. A diferença de AP foi pequena. Para escolher entre eles, considerei o desempenho no limiar que a equipe usaria para revisar os casos.

## Por que uma compra gerou alerta?

Calculei as contribuições SHAP dos 77 alertas do Random Forest. **V14, V10 e V12** tiveram o maior impacto absoluto médio nessa fila. Em seguida, selecionei o alerta de menor escore de cada classe para comparar um acerto com um erro.

![Efeito das seis principais variáveis e soma das demais contribuições na fraude detectada e no falso alarme](figuras/alertas-shap.png)

- **Fraude identificada, linha 14338.** V4 elevou o escore em 0,124 e V14 em 0,045. V10 e V12 reduziram o escore em cerca de 0,128 no total. O resultado foi 0,318. Em 0,50, essa fraude passaria sem alerta.
- **Falso alarme, linha 114902.** V17 e V12 contribuíram com +0,101 e +0,094. O escore chegou a 0,440, suficiente para mandar uma transação legítima para revisão.

Os efeitos são somados à referência do modelo. O notebook confere essa soma para cada alerta. Como V1 a V28 passaram por PCA, não é possível atribuir esses efeitos a hábitos específicos de consumo. Os escores também exigiriam calibração antes de serem interpretados como probabilidades reais de fraude.

## Preparação e treinamento

1. Li o CSV diretamente com `pandas.read_csv` e conferi a distribuição de classes e os valores ausentes. Mantive uma ocorrência de cada linha idêntica para reduzir a repetição de casos entre conjuntos. Foram removidas 1.081 repetições, incluindo 19 da classe de fraude. Restaram 283.726 linhas e 473 fraudes.
2. Mantive `Time` e os 28 componentes de PCA. Substituí `Amount` por `np.log1p(Amount)` para reduzir a influência de valores extremos e preservar os zeros.
3. Separei treino (60%), validação (20%) e teste (20%) com estratificação e semente 42. O `StandardScaler` faz parte de cada `Pipeline` e aprende somente com os dados de treino de cada ajuste.
4. Treinei a regressão logística com e sem pesos, usei `class_weight="balanced"` no Random Forest e ajustei o peso positivo do XGBoost. A distribuição da validação e do teste foi preservada.
5. No XGBoost, o `GridSearchCV` avaliou seis combinações em três divisões estratificadas do treino. O maior recall médio (83,42%) veio de `max_depth=3` e `scale_pos_weight=100`. Depois, comparei os quatro modelos em 0,50 e 0,30 na validação.

## O que acrescentei ao roteiro da aula

Separei a escolha do limiar da avaliação final, comparei a logística com e sem balanceamento e apliquei o ajuste de limiar ao Random Forest dentro do fluxo de avaliação. Também contei os alertas adicionais e usei o SHAP para explicar tanto uma fraude identificada quanto um falso alarme.

Sem identificador único, linhas iguais podem representar transações distintas. A remoção dessas linhas é uma hipótese do estudo. O recall caiu de 86,17% na validação para 75,79% no teste. Com apenas 95 fraudes no teste, cada caso muda o recall em cerca de um ponto percentual. O próximo experimento seria separar os dados por tempo para medir o desempenho em transações futuras.

## Como reproduzir

- **Google Colab** — abra o [Colab](https://colab.research.google.com/), envie o [notebook](deteccao_fraude.ipynb) e selecione **Ambiente de execução → Executar tudo**. Basta uma sessão com CPU e acesso à internet.
- **Ambiente local** — use Python 3.12, instale as [dependências](requirements.txt) com `python -m pip install -r requirements.txt` e abra o notebook no VS Code com a extensão Jupyter ou em um servidor Jupyter.

A leitura do CSV ocorre pelo endereço público. O repositório contém o código, as saídas e os gráficos, sem incluir a base de transações.
