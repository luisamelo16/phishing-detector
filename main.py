import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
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


