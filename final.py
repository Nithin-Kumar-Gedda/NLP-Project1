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

# x_train,x_val,y_train,y_val = train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)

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

X_word_full = word_vectorizer.fit_transform(x)
X_char_full = char_vectorizer.fit_transform(x)
X_full = hstack([X_word_full, X_char_full])

final_model = LinearSVC(random_state=42) #model
final_model.fit(X_full, y)

# testing

hold_data = pd.read_csv("holdback_no_targets.csv")
hold_data["samples"] = hold_data["samples"].apply(clean_text)

x_word = word_vectorizer.transform(hold_data["samples"])
x_char = char_vectorizer.transform(hold_data["samples"])

xh_test = hstack([x_word, x_char])

preds = final_model.predict(xh_test) #prediction of holdback data


submission =pd.DataFrame({
    "id": hold_data["id"],
    "targets":preds
})

submission.to_csv("predictions_Nithin_1814941.csv", index=False)


