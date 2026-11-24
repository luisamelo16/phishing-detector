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

print(df.head())
print("\nContagem de rótulos (1 = spam, 0 = não spam):")
print(df['rotulo'].value_counts(dropna=False))
