import re
from pathlib import Path

import joblib
import nltk
import numpy as np
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

nltk.download("stopwords", quiet=True)

STOP_WORDS = set(stopwords.words("english"))
STEMMER = PorterStemmer()
MODEL_PATH = Path("spam_detector_pipeline.joblib")


def preprocess_text(text: str) -> str:
    """Normalize URLs/numbers, tokenize words, remove stopwords, and stem."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " urltoken ", text)
    text = re.sub(r"[$€£¥]|\b\d+\b", " numtoken ", text)
    tokens = re.findall(r"\b[a-z_]{2,}\b", text)
    cleaned_tokens = [
        STEMMER.stem(token) for token in tokens if token not in STOP_WORDS
    ]
    return " ".join(cleaned_tokens)


def load_dataset(csv_path: str = "spam.csv") -> pd.DataFrame:
    """Load a CSV dataset if available, otherwise fall back to a demo set."""
    path = Path(csv_path)
    if path.exists():
        df = pd.read_csv(path, encoding="latin-1")
        if {"v1", "v2"}.issubset(df.columns):
            df = df.rename(columns={"v1": "label", "v2": "text"})
        elif {"category", "message"}.issubset(df.columns):
            df = df.rename(columns={"category": "label", "message": "text"})
        return df[["label", "text"]]

    return pd.DataFrame(
        {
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
    )


def read_terminal_email() -> str:
    """Read single-line or multi-line email input from the terminal."""
    print("\nPaste or write an email below.")
    print("Press Enter on an empty line to classify, or type 'quit' to exit:")
    lines = []
    while True:
        line = input()
        if line.strip().lower() in {"quit", "exit"} and not lines:
            return "QUIT"
        if line == "":
            break
        lines.append(line)
    return "\n".join(lines).strip()


def interactive_terminal_test(model_path: Path = MODEL_PATH) -> None:
    """Prompt the user in the terminal and classify each entered message."""
    if not model_path.exists():
        print("Saved model not found. Training pipeline first...")
        train_and_evaluate()

    model = joblib.load(model_path)

    while True:
        email_text = read_terminal_email()
        if email_text == "QUIT":
            print("Exiting interactive spam tester.")
            break
        if not email_text:
            print("No text entered. Try again.")
            continue

        cleaned = preprocess_text(email_text)
        pred = int(model.predict([cleaned])[0])

        confidence_note = ""
        clf = model.named_steps.get("clf")
        if hasattr(clf, "decision_function"):
            score = float(
                clf.decision_function(
                    model.named_steps["tfidf"].transform([cleaned])
                )[0]
            )
            confidence_note = f" (SVM margin score: {score:+.3f})"

        if pred == 1:
            print(f"\nResult: SPAM (likely spam or phishing){confidence_note}")
        else:
            print(f"\nResult: NOT SPAM / HAM (legitimate){confidence_note}")


def train_and_evaluate() -> None:
    # 1. Load & clean data
    raw_df = load_dataset("spam.csv")
    df = (
        raw_df.dropna(subset=["label", "text"])
        .drop_duplicates(subset=["text"])
        .copy()
    )
    df["target"] = (
        df["label"].astype(str).str.strip().str.lower().map({"ham": 0, "spam": 1})
    )
    df = df.dropna(subset=["target"]).copy()
    df["target"] = df["target"].astype(int)
    df["clean_text"] = df["text"].apply(preprocess_text)

    # Adjust test_size/splits safely if running on a tiny demo dataset
    min_class_count = df["target"].value_counts().min()
    n_splits = min(5, int(min_class_count))
    test_size = 0.2 if len(df) >= 20 else 0.25

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"],
        df["target"],
        test_size=test_size,
        random_state=42,
        stratify=df["target"],
    )

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    # 2. Tune Multinomial Naive Bayes and Linear SVM with GridSearchCV
    experiments = {
        "Multinomial Naive Bayes": (
            Pipeline(
                steps=[
                    ("tfidf", TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2))),
                    ("clf", MultinomialNB()),
                ]
            ),
            {
                "tfidf__min_df": [1, 2],
                "tfidf__max_features": [5000, 10000],
                "clf__alpha": [0.1, 0.5, 1.0],
            },
        ),
        "Linear SVM (LinearSVC)": (
            Pipeline(
                steps=[
                    ("tfidf", TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2))),
                    ("clf", LinearSVC(random_state=42)),
                ]
            ),
            {
                "tfidf__min_df": [1, 2],
                "tfidf__max_features": [5000, 10000],
                "clf__C": [0.1, 0.5, 1.0, 2.0],
                "clf__class_weight": [None, "balanced"],
            },
        ),
    }

    best_estimators = {}
    best_overall_name = None
    best_overall_f1 = -1.0

    print(
        f"{'Model':25s} | {'CV F1':7s} | {'Test Acc':8s} | "
        f"{'Prec':6s} | {'Rec':6s} | {'Test F1':7s}"
    )
    print("-" * 76)

    for name, (pipeline, param_grid) in experiments.items():
        grid = GridSearchCV(
            pipeline,
            param_grid=param_grid,
            scoring="f1",
            cv=cv,
            n_jobs=-1,
        )
        grid.fit(X_train, y_train)
        best_pipe = grid.best_estimator_
        best_estimators[name] = best_pipe

        preds = best_pipe.predict(X_test)
        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds, zero_division=0)
        rec = recall_score(y_test, preds, zero_division=0)
        f1 = f1_score(y_test, preds, zero_division=0)

        print(
            f"{name:25s} | {grid.best_score_:7.4f} | {acc:8.4f} | "
            f"{prec:6.4f} | {rec:6.4f} | {f1:7.4f}"
        )
        print(f"   Best params ({name}): {grid.best_params_}")

        if f1 > best_overall_f1:
            best_overall_f1 = f1
            best_overall_name = name

    # 3. Detailed evaluation & error inspection on the best model
    winner = best_estimators[best_overall_name]
    winner_preds = winner.predict(X_test)

    print(f"\nBest Model: {best_overall_name}")
    print("Confusion Matrix [rows=Actual (0=Ham, 1=Spam), cols=Predicted]:")
    print(confusion_matrix(y_test, winner_preds))
    print("\nClassification Report:")
    print(
        classification_report(
            y_test, winner_preds, target_names=["Ham", "Spam"], zero_division=0
        )
    )

    false_positives = X_test[(y_test == 0) & (winner_preds == 1)]
    false_negatives = X_test[(y_test == 1) & (winner_preds == 0)]
    print(f"False Positives (Ham -> Spam): {len(false_positives)}")
    for msg in false_positives.head(5):
        print(f"  [FP] {msg}")

    print(f"False Negatives (Spam -> Ham): {len(false_negatives)}")
    for msg in false_negatives.head(5):
        print(f"  [FN] {msg}")

    # 4. Inspect top spam n-grams when LinearSVC is selected
    clf = winner.named_steps["clf"]
    vec = winner.named_steps["tfidf"]
    if hasattr(clf, "coef_"):
        feature_names = np.array(vec.get_feature_names_out())
        top_spam_idx = np.argsort(clf.coef_[0])[-15:]
        print("\nTop Spam N-Grams:", feature_names[top_spam_idx].tolist())

    # 5. Save best pipeline to disk
    joblib.dump(winner, MODEL_PATH)
    print(f"\nSaved best pipeline to {MODEL_PATH.resolve()}")

    # 6. Score sample unseen messages
    sample_emails = [
        "Hi team, the sprint planning doc is ready for feedback.",
        "Act now! Claim your free prize before it expires tonight!",
    ]
    cleaned_samples = [preprocess_text(m) for m in sample_emails]
    sample_preds = winner.predict(cleaned_samples)
    print("\nSample Predictions:")
    for raw_msg, pred in zip(sample_emails, sample_preds):
        label = "SPAM" if pred == 1 else "HAM"
        print(f"  [{label}] {raw_msg}")


def main() -> None:
    train_and_evaluate()
    interactive_terminal_test(MODEL_PATH)


if __name__ == "__main__":
    main()