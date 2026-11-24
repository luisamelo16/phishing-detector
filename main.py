import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
df = pd.read_csv('mensagens_spam_dataset.csv')

# Converte 'spam' para 1 e 'nao_spam' para 0
df['rotulo'] = df['rotulo'].map({'spam': 1, 'nao_spam': 0})

X = df['mensagem']
y = df['rotulo']

# Divide 80% para treino e 20% para teste
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Cria o vetorizador
vetorizador = TfidfVectorizer()

# Aprende o vocabulário APENAS nos dados de treino e transforma em números
X_train_tfidf = vetorizador.fit_transform(X_train)

# Apenas transforma os dados de teste usando o vocabulário já aprendido
X_test_tfidf = vetorizador.transform(X_test)

modelo = MultinomialNB()
modelo.fit(X_train_tfidf, y_train)

previsoes_treino = modelo.predict(X_train_tfidf)
previsoes_teste = modelo.predict(X_test_tfidf)

modelos = {
    "Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(),
    "Linear SVC": LinearSVC(),
    "Random Forest": RandomForestClassifier(random_state=42)
}

for nome, modelo in modelos.items():
    modelo.fit(X_train_tfidf, y_train)
    acc_treino = accuracy_score(y_train, modelo.predict(X_train_tfidf))
    acc_teste = accuracy_score(y_test, modelo.predict(X_test_tfidf))
    print(f"{nome:20} | Treino: {acc_treino:.2%} | Teste: {acc_teste:.2%}")
