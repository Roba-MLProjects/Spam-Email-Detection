# Spam Email Detection

Classifies emails and messages as **Spam** or **Ham** (legitimate) using text normalization, NLTK stop-word removal and Porter stemming, sublinear TF-IDF n-gram features, and 5-fold stratified `GridSearchCV` tuning across **Multinomial Naive Bayes** and **Linear SVM (`LinearSVC`)**, complete with error diagnostics, model persistence via `joblib`, and an interactive terminal tester.

## Project Overview

- **Problem Type:** Binary Text Classification (`ham` = `0`, `spam` = `1`)
- **Text Preprocessing (`preprocess_text`):**
  - Lowercases raw text and normalizes URLs (`urltoken`) and currency/numbers (`numtoken`) so phishing links and prize/loan amounts remain informative.
  - Tokenizes alphabetic/underscore tokens (`length >= 2`), removes English stop words (`nltk.corpus.stopwords`), and stems words with `PorterStemmer`.
- **Feature Extraction & Tuning:**
  - Uses `TfidfVectorizer` (`ngram_range=(1, 2)`, `sublinear_tf=True`) inside scikit-learn `Pipeline` objects.
  - Tunes hyperparameters (`tfidf__min_df`, `tfidf__max_features`, `MultinomialNB` `alpha`, and `LinearSVC` `C` and `class_weight`) using `StratifiedKFold` and `GridSearchCV` optimizing for `f1`.
- **Evaluation & Diagnostics:**
  - Compares cross-validation F1 (`CV F1`) and holdout test metrics (`Accuracy`, `Precision`, `Recall`, `F1-Score`).
  - Prints a confusion matrix, full classification report, false positives (`Ham -> Spam`), false negatives (`Spam -> Ham`), and top spam n-grams when `LinearSVC` wins.
- **Persistence & Interactive Testing:**
  - Saves the top-performing pipeline to `spam_detector_pipeline.joblib`.
  - Launches an interactive terminal prompt (`interactive_terminal_test`) where you can paste or type single-line or multi-line messages for live classification.

## Project Structure

```text
spam-email-detection/
├── .gitignore
├── README.md
├── requirements.txt
├── spam_email_detection.py
├── spam.csv                        # Optional dataset (falls back to built-in sample if absent)
└── spam_detector_pipeline.joblib   # Generated serialized model pipeline


Setup & Execution
1. Clone the repository:
git clone [https://github.com/Roba-MLProjects/spam-email-detection.git](https://github.com/Roba-MLProjects/spam-email-detection.git)
cd spam-email-detection

2. Create and activate a virtual environment:
python -m venv .venv
.venv\Scripts\Activate.ps1
# On Linux/macOS: source .venv/bin/activate

3. Install dependencies:
pip install -r requirements.txt
(Required packages: joblib, nltk, numpy, pandas, scikit-learn.)
4. Add dataset (optional) & run:
Place a CSV dataset named spam.csv in the project root (supports label/text, v1/v2, or category/message column names; otherwise a built-in sample set is used automatically) and run:

python spam_email_detection.py

Interactive Terminal Testing
Once training completes, the script enters interactive mode:

Paste or type an email or message in the terminal.

Press Enter on an empty line to classify the message as SPAM or NOT SPAM / HAM (including an SVM margin score when LinearSVC is the loaded estimator).

Type quit or exit on a fresh line and press Enter to exit.

To test messages directly using an already-saved spam_detector_pipeline.joblib without retraining:

python -c "from spam_email_detection import interactive_terminal_test; interactive_terminal_test()"

## Model Benchmark

Run `spam_email_detection.py` in the VS Code integrated terminal (`.venv` active), then copy the printed `CV F1`, `Test Acc`, `Prec`, `Rec`, and `Test F1` values into the table below:

| Model | Best CV F1 | Test Acc | Prec | Rec | Test F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Multinomial Naive Bayes | *paste score* | *paste score* | *paste score* | *paste score* | *paste score* |
| Linear SVM (`LinearSVC`) | *paste score* | *paste score* | *paste score* | *paste score* | *paste score* |