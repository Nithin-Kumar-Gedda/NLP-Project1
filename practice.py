import pandas as pd
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
# from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report,confusion_matrix
from sklearn.svm import LinearSVC
from scipy.sparse import hstack

 
df = pd.read_csv("train.csv")  #load dataset

# print(df.head())
# print(df['targets'].value_counts())
# print(df['samples'].str.len().describe())

def clean_text(text):
    text = re.sub(r"http\S+", " URL ", text)
    text = re.sub(r"@\w+", " USER ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

df["samples"] = df["samples"].apply(clean_text)

x = df["samples"]
y = df["targets"]

x_train,x_val,y_train,y_val = train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)

# vectors = TfidfVectorizer(
#           analyzer="char",
#           ngram_range=(3, 5),
#           min_df=3,
#           max_features=50000
#         )

# xt_vec = vectors.fit_transform(x_train)
# xv_vec = vectors.transform(x_val)

#Word-level
word_vectorizer = TfidfVectorizer(
    analyzer="word",
    ngram_range=(1, 2),
    max_features=30000,
    lowercase=True
)

# Character-level
char_vectorizer = TfidfVectorizer(
    analyzer="char",
    ngram_range=(3, 5),
    min_df=3,
    max_features=50000
)

X_train_word = word_vectorizer.fit_transform(x_train)
X_val_word = word_vectorizer.transform(x_val)

X_train_char = char_vectorizer.fit_transform(x_train)
X_val_char = char_vectorizer.transform(x_val)

# Combine
X_train_vec = hstack([X_train_word, X_train_char])
X_val_vec = hstack([X_val_word, X_val_char])

# model = LogisticRegression(
#         # multi_class= "multinomial",
#         max_iter= 1000,
#         n_jobs=1
#         )


model = LinearSVC(random_state=42)
model.fit(X_train_vec,y_train)

y_pred = model.predict(X_val_vec)

print(classification_report(y_val,y_pred))
print(confusion_matrix(y_val,y_pred))
