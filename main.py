# ============================================
# SENTIMENT ANALYSIS PROJECT
# ============================================

# IMPORT LIBRARIES
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

from google.colab import files


# ============================================
# UPLOAD DATASET
# ============================================

uploaded = files.upload()


# ============================================
# LOAD DATASET
# ============================================

df = pd.read_csv(
    "twitter.csv",
    encoding='latin-1',
    header=None
)

# KEEP REQUIRED COLUMNS
df = df[[0, 5]]

# RENAME COLUMNS
df.columns = ['sentiment', 'tweet']

print(df.head())


# ============================================
# CONVERT LABELS
# 0 = Negative
# 4 = Positive
# ============================================

df['sentiment'] = df['sentiment'].map({
    0: 0,
    4: 1
})

# REMOVE EMPTY VALUES
df.dropna(inplace=True)


# ============================================
# INPUT AND OUTPUT
# ============================================

X = df['tweet']
y = df['sentiment']


# ============================================
# TF-IDF VECTORIZATION
# ============================================

vectorizer = TfidfVectorizer(stop_words='english')

X = vectorizer.fit_transform(X)


# ============================================
# SPLIT DATA
# ============================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# ============================================
# TRAIN MODEL
# ============================================

model = MultinomialNB()

model.fit(X_train, y_train)


# ============================================
# PREDICTION
# ============================================

y_pred = model.predict(X_test)


# ============================================
# ACCURACY
# ============================================

accuracy = accuracy_score(y_test, y_pred)

print("\nMODEL ACCURACY:")
print(accuracy * 100, "%")


# ============================================
# CUSTOM TESTING
# ============================================

while True:

    print("\n---------------------------")

    tweet = input("Enter Tweet: ")

    tweet_vector = vectorizer.transform([tweet])

    prediction = model.predict(tweet_vector)

    if prediction[0] == 1:
        print("\nPOSITIVE SENTIMENT 😊")
    else:
        print("\nNEGATIVE SENTIMENT 😞")

    choice = input("\nTest another tweet? (yes/no): ")

    if choice.lower() != 'yes':
        break


print("\nPROJECT COMPLETED")