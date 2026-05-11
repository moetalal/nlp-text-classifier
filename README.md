# NLP Text Classifier

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange?logo=scikit-learn)](https://scikit-learn.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

A production-ready multi-class text classification library using TF-IDF feature extraction with your choice of Logistic Regression, Linear SVM, or Naïve Bayes. Train on any labeled CSV in seconds.

## Features

| Feature | Detail |
|---|---|
| **Algorithms** | Logistic Regression, Linear SVM, Multinomial Naïve Bayes |
| **Feature extraction** | TF-IDF with unigrams + bigrams, sublinear TF |
| **Evaluation** | Test-set accuracy + stratified k-fold cross-validation |
| **Batch inference** | Classify entire CSV files |
| **Persistence** | Save/load models with joblib |
| **CLI** | `demo`, `train`, `classify` subcommands |

## Quick Start

```bash
pip install -r requirements.txt

# Run built-in demo (news topic classification)
python text_classifier.py demo

# Train on your own CSV
python text_classifier.py train data.csv \
    --text-col text \
    --label-col category \
    --model logreg \
    --save my_model.joblib

# Classify a single string
python text_classifier.py classify \
    --model my_model.joblib \
    --text "Apple announces new MacBook Pro with M4 chip"

# Classify a whole CSV
python text_classifier.py classify \
    --model my_model.joblib \
    --csv new_articles.csv \
    --output predictions.csv
```

## Demo Output

```
NLP Text Classifier — Demo (4-class news topics)
Dataset: 24 samples across 4 classes
Classes: ['business', 'health', 'sports', 'technology']

— Model: LOGREG —
  Test accuracy : 83.3%
  CV accuracy   : 79.2% ± 8.3%

Inference examples (LogReg model):
  [technology  ] (91%) New AI model from OpenAI surpasses human performance...
  [sports      ] (88%) Manchester United signs new striker for record transfer fee
  [business    ] (85%) Stock market crashes as inflation data comes in higher...
  [health      ] (90%) Researchers discover new antibiotic effective against...
```

## Library Usage

```python
from text_classifier import TextClassifier

clf = TextClassifier(model_name="logreg")

# Train
results = clf.train(texts, labels, test_size=0.2, cv_folds=5)
print(f"Accuracy: {results['test_accuracy']:.1%}")

# Predict
predictions = clf.predict(["New GPU shatters benchmark records"])
print(predictions[0])
# {'text': '...', 'label': 'technology', 'confidence': 0.93, 'top_3': [...]}

# Save / Load
clf.save("model.joblib")
clf.load("model.joblib")
```

## Tech Stack

| Component | Library |
|---|---|
| Feature extraction | scikit-learn `TfidfVectorizer` |
| Classification | `LogisticRegression`, `LinearSVC`, `MultinomialNB` |
| Evaluation | `classification_report`, `cross_val_score` |
| Serialization | `joblib` |

## License

MIT
