import re
import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

# Download NLTK stopwords once if not already present
nltk.download("stopwords", quiet=True)

STOP_WORDS = set(stopwords.words("english"))
STEMMER = PorterStemmer()


def preprocess_text(text: str) -> str:
    """Lowercase, tokenize words, remove stopwords, and apply Porter stemming."""
    text = str(text).lower()
    # Keep alphabetic tokens (length >= 2)
    tokens = re.findall(r"\b[a-z]{2,}\b", text)
    cleaned_tokens = [
        STEMMER.stem(token) for token in tokens if token not in STOP_WORDS
    ]
    return " ".join(cleaned_tokens)


# 1. Load dataset (replace with pd.read_csv("spam.csv") when using your CSV)
sample_data = {
    "label": [
        "ham", "spam", "ham", "spam", "ham", "spam",
        "ham", "spam", "ham", "spam", "ham", "spam",
    ],
    "text": [
        "Hey, are we still meeting for the project review at 3 PM?",
        "URGENT! You won a $1,000 gift card. Click here to claim now!",
        "Can you send over the updated budget sheet before tomorrow morning?",
        "Free entry in 2 a wkly comp to win FA Cup final tkts! Text WIN to 80082",
        "Thanks for the notes from today's standup meeting.",
        "Congratulations! Your account has been selected for a cash reward. Reply YES",
        "Let's grab lunch after the deployment check finishes.",
        "WINNER!! Claim your free vacation voucher by visiting our link today.",
        "Please review the pull request when you have a moment.",
        "Limited time offer: cheap loans approved instantly with no credit check!",
        "I pushed the latest fix to the staging branch.",
        "Alert: suspicious login detected. Verify your password immediately at http://example.com",
    ],
}
df = pd.DataFrame(sample_data)

# Normalize target labels to binary (1 = spam, 0 = ham)
df["target"] = df["label"].str.strip().str.lower().map({"ham": 0, "spam": 1})
df["clean_text"] = df["text"].apply(preprocess_text)

# 2. Stratified train/test split (preserves spam vs. ham ratio)
X_train, X_test, y_train, y_test = train_test_split(
    df["clean_text"],
    df["target"],
    test_size=0.25,
    random_state=42,
    stratify=df["target"],
)

# 3. Benchmark Multinomial Naive Bayes vs. Linear SVM with TF-IDF
models = {
    "Multinomial Naive Bayes": Pipeline(
        steps=[
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=5000)),
            ("clf", MultinomialNB(alpha=0.5)),
        ]
    ),
    "Linear SVM (LinearSVC)": Pipeline(
        steps=[
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=5000)),
            ("clf", LinearSVC(C=1.0, random_state=42)),
        ]
    ),
}

print(f"{'Model':25s} | {'Accuracy':8s} | {'Precision':9s} | {'Recall':6s} | {'F1':6s}")
print("-" * 68)

for name, pipe in models.items():
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds, zero_division=0)
    rec = recall_score(y_test, preds, zero_division=0)
    f1 = f1_score(y_test, preds, zero_division=0)
    print(f"{name:25s} | {acc:8.4f} | {prec:9.4f} | {rec:6.4f} | {f1:6.4f}")

# 4. Detailed report on Linear SVM
best_model = models["Linear SVM (LinearSVC)"]
best_preds = best_model.predict(X_test)
print("\nLinear SVM Classification Report:")
print(classification_report(y_test, best_preds, target_names=["Ham", "Spam"], zero_division=0))

# 5. Test on unseen messages
new_emails = [
    "Hi team, the sprint planning doc is ready for feedback.",
    "Act now! Claim your free prize before it expires tonight!",
]
new_cleaned = [preprocess_text(msg) for msg in new_emails]
new_preds = best_model.predict(new_cleaned)
for msg, pred in zip(new_emails, new_preds):
    label_str = "SPAM" if pred == 1 else "HAM"
    print(f"[{label_str}] {msg}")