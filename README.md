# Detector de Spam com Machine Learning

Modelo de Processamento de Linguagem Natural (PLN) desenvolvido em Python par a classificar mensagens de texto automaticamente entre **Spam** e **Não Spam**, comparando diferentes famílias de algoritmos de aprendizado supervisionado.

## Sobre o Projeto

O objetivo deste projeto é aplicar técnicas fundamentais de aprendizado de máquina supervisionado para filtragem de texto. O fluxo contempla desde a preparação e balanceamento de dados rotulados até a vetorização textual e avaliação de métricas de desempenho. 

## Limitações do Dataset

* **Tamanho da base:** O dataset utilizado neste projeto (`mensagens_spam_dataset.csv`) foi estruturado com **500 mensagens** rotuladas. Embora esse volume seja suficiente para validar o pipeline, testar a vetorização TF-IDF e comparar o comportamento entre os quatro algoritmos, um modelo destinado a produção exigiria **milhares de exemplos** para cobrir a diversidade real de vocabulário, gírias, variações de escrita e novos padrões de golpes.
* **Escassez de dados em português:** A maior parte dos datasets públicos clássicos de detecção de spam (como o *SMS Spam Collection*) está disponível apenas em inglês. Diante da dificuldade de encontrar bases públicas abertas e bem rotuladas em **português**, o conjunto de dados foi construído e organizado manualmente para viabilizar o treinamento e os testes no idioma.

## Tecnologias Utilizadas

* **Python 3**
* **Pandas** — leitura e manipulação da base de dados rotulada
* **Scikit-learn** — divisão estratificada (`train_test_split`), vetorização textual (`TfidfVectorizer`), treinamento de modelos e cálculo de acurácia (`accuracy_score`)

* ## Resultados:
modelos                  accuracy
Naive Bayes          | Treino: 100.00% | Teste: 100.00%
Logistic Regression  | Treino: 100.00% | Teste: 100.00%
Linear SVC           | Treino: 100.00% | Teste: 100.00%
Random Forest        | Treino: 100.00% | Teste: 100.00%
