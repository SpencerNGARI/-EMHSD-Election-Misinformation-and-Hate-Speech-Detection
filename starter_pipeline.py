"""
SDS 2402 Capstone - Starter pipeline
=====================================
Fill in every TODO. Keep the function names so your code is easy to mark.
Run:  python starter_pipeline.py
Install: pip install pandas numpy scikit-learn matplotlib vaderSentiment
"""
import re
import emoji
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer

_RT_PREFIX_RE = re.compile(r"^\s*RT\b\s*@\w+:?\s*", re.IGNORECASE)
_URL_RE = re.compile(
    r"\[[^\]]*\]\(\s*[^)\s]+\s*\)|https?://\S*[^\s!?.,;:)\]}]+|www\.\S*[^\s!?.,;:)\]}]+|(?<![\w@])(?:[a-z0-9-]+\.)+[a-z]{2,}/\S*[^\s!?.,;:)\]}]+",
    re.IGNORECASE,
)
_MENTION_RE = re.compile(r"@\w+")
_HASHTAG_RE = re.compile(r"#(\w+)")
_ELONGATION_RE = re.compile(r"([^\W\d_])\1{2,}")
_QUOTE_RE = re.compile(r"""["\u201c\u201d\u2018\u2019`]""")
_WHITESPACE_RE = re.compile(r"\s+")

DATA = Path(__file__).parent / "data"
LEX = Path(__file__).parent / "lexicons" / "election_lexicon.csv"

# Task 6 context pattern from notebooks/06_error_analysis.ipynb.
_CONTEXT_RE = re.compile(
    r"(false\s*:|fake\s*:|debunk|ignore this|stop sharing|no, the|not true|"
    r"we checked|misinformation|fact check|reported|shame on|"
    r"can someone confirm|is it true|anyone know|asking for)",
    re.IGNORECASE,
)
_LEXICON_CATEGORIES = ("hate_cue", "misinfo_cue", "debunk_cue", "counter_cue")
_LEXICON_CACHE = None


def _get_lexicon_patterns():
    global _LEXICON_CACHE
    if _LEXICON_CACHE is None:
        lexicon = pd.read_csv(LEX, usecols=["term", "category"])
        category_indices = {
            category: index
            for index, category in enumerate(_LEXICON_CATEGORIES)
        }
        patterns = []
        for row in lexicon.itertuples(index=False):
            term = str(row.term).lower()
            if term.startswith("#"):
                term = term[1:]
            category_index = category_indices[row.category]
            patterns.append(
                (
                    category_index,
                    re.compile(r"(?<!\w)" + re.escape(term) + r"(?!\w)"),
                )
            )
        _LEXICON_CACHE = tuple(patterns)
    return _LEXICON_CACHE


def _context_features(texts):
    raw_texts = list(texts)
    values = np.fromiter(
        (1.0 if _CONTEXT_RE.search(str(text)) else 0.0 for text in raw_texts),
        dtype=np.float64,
        count=len(raw_texts),
    ).reshape(-1, 1)
    return csr_matrix(values)


def _group_key(text):
    if not isinstance(text, str):
        text = ""
    text = re.sub(r"^\s*RT\s+@\w+:?\s*", "", text, count=1, flags=re.IGNORECASE)
    return _WHITESPACE_RE.sub(" ", text.lower()).strip()


def load_data():
    train = pd.read_csv(DATA / "tweets_train.csv", parse_dates=["created_at"])
    test = pd.read_csv(DATA / "tweets_test.csv", parse_dates=["created_at"])
    return train, test


# ---------------- Task 1: Explore and extract information ----------------
def extract_info(df):
    """Return a copy enriched with tweet mentions, links, candidates, and sentiment."""
    df = df.copy()
    df["hashtags"] = df["text"].str.findall(r"#\w+")

    # Fill missing text only for derived fields so regexes and sentiment scoring are safe.
    raw_text = df["text"].fillna("").astype("string")

    # Preserve every @handle as written, including repeated mentions.
    df["mentions"] = raw_text.str.findall(r"@\w+")

    # Recognize full URLs, www links, and bare domains such as bit.ly/xxxx.
    url_pattern = r"(?i)(?:https?://\S+|www\.\S+|(?<![@\w])(?:[a-z0-9-]+\.)+[a-z]{2,}(?:/\S*)?)"
    df["has_url"] = raw_text.str.contains(url_pattern, regex=True, na=False)

    # RT must be the first whole word after optional leading whitespace.
    df["is_retweet"] = raw_text.str.match(r"^\s*RT\b", case=False, na=False)

    # Substring matching counts campaign hashtags such as #SimiyuForPresident as mentions.
    candidate_mentions = pd.DataFrame(
        {
            "Simiyu": raw_text.str.contains("Simiyu", case=False, regex=False, na=False),
            "Wairimu": raw_text.str.contains("Wairimu", case=False, regex=False, na=False),
            "Rotich": raw_text.str.contains("Rotich", case=False, regex=False, na=False),
        },
        index=df.index,
    )
    df["mentions_simiyu"] = candidate_mentions["Simiyu"]
    df["mentions_wairimu"] = candidate_mentions["Wairimu"]
    df["mentions_rotich"] = candidate_mentions["Rotich"]

    # Keep per-candidate booleans and distinguish one, multiple, or no candidates.
    candidate_count = candidate_mentions.sum(axis=1)
    candidate = pd.Series("none", index=df.index, dtype="object")
    for name in candidate_mentions.columns:
        candidate = candidate.mask(
            candidate_count.eq(1) & candidate_mentions[name],
            name,
        )
    df["candidate"] = candidate.mask(candidate_count.ge(2), "multiple")

    # Score the original, uncleaned text because VADER uses case, punctuation, and emojis.
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    analyzer = SentimentIntensityAnalyzer()
    df["sentiment"] = raw_text.map(
        lambda text: analyzer.polarity_scores(text)["compound"]
    )
    return df


# ---------------- Task 2: Preprocess ----------------
def clean_text(text):
    """Normalize tweets while preserving quote scope with a ``qtmark`` token."""
    # Non-string or missing values should be safe to clean without raising errors.
    if not isinstance(text, str):
        return ""

    # Remove a leading retweet marker and its source account without disturbing other mentions.
    text = _RT_PREFIX_RE.sub("", text, count=1)

    # Replace links, including markdown links and bare shorteners, while retaining a URL signal.
    text = _URL_RE.sub(
        lambda match: (
            " urltoken"
            if match.end() < len(text) and text[match.end()] in "!?.,;:)]}"
            else " urltoken "
        ),
        text,
    )

    # Replace account names with a token so mentions remain informative without specific handles.
    text = _MENTION_RE.sub(" usertoken ", text)

    # Keep hashtag topics while dropping only the marker character.
    text = _HASHTAG_RE.sub(r"\1", text)

    # Turn emojis into word tokens because default sklearn tokenizers drop raw emoji characters.
    text = emoji.demojize(text, delimiters=(" emoji_", " "))

    # Normalize case before tokenization and spelling-variant handling.
    text = text.lower()

    # Collapse long letter runs to two characters, preserving doubled vowels in Swahili words.
    text = _ELONGATION_RE.sub(lambda match: match.group(1) * 2, text)

    # Replace quote marks with a token so quoted text can differ from plain claims.
    text = _QUOTE_RE.sub(" qtmark ", text)

    # Normalize spacing so token counts do not depend on original whitespace.
    return _WHITESPACE_RE.sub(" ", text).strip()


# ---------------- Task 3: Features ----------------
def build_features(train_text, test_text):
    """Return training/test feature matrices and the train-fitted TF-IDF vectorizer."""
    train_text = list(train_text)
    test_text = list(test_text)
    vectorizer = TfidfVectorizer(
        preprocessor=clean_text,
        token_pattern=r"(?u)\b\w\w+\b",
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
    )
    train_tfidf = vectorizer.fit_transform(train_text)
    test_tfidf = vectorizer.transform(test_text)
    X_train = hstack(
        (train_tfidf, lexicon_features(train_text), _context_features(train_text)),
        format="csr",
    )
    X_test = hstack(
        (test_tfidf, lexicon_features(test_text), _context_features(test_text)),
        format="csr",
    )
    return X_train, X_test, vectorizer


def lexicon_features(texts):
    """Return four log-scaled lexicon cue-count features as a sparse matrix."""
    cleaned_texts = [clean_text(text) for text in texts]
    counts = np.zeros((len(cleaned_texts), len(_LEXICON_CATEGORIES)), dtype=np.float64)
    patterns = _get_lexicon_patterns()
    for row_index, text in enumerate(cleaned_texts):
        for category_index, pattern in patterns:
            counts[row_index, category_index] += len(pattern.findall(text))
    return csr_matrix(np.log1p(counts))


# ---------------- Task 4-5: Model and evaluate ----------------
def _make_model(alpha):
    features = FeatureUnion(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    preprocessor=clean_text,
                    token_pattern=r"(?u)\b\w\w+\b",
                    ngram_range=(1, 2),
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
            ("lexicon", FunctionTransformer(lexicon_features, validate=False)),
            ("context", FunctionTransformer(_context_features, validate=False)),
        ]
    )
    return Pipeline(
        [
            ("features", features),
            ("clf", MultinomialNB(alpha=alpha)),
        ]
    )


def train_and_evaluate(train):
    """Tune grouped-CV Naive Bayes and return the fitted model and evaluation metrics."""
    from src.config import RANDOM_SEED

    labels = ["normal", "misinformation", "hate_speech"]
    alpha_grid = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
    texts = train["text"].fillna("").astype(str)
    target = train["label"]
    groups = texts.map(_group_key)

    outer_cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_SEED,
    )
    train_indices, validation_indices = next(
        outer_cv.split(texts, target, groups)
    )
    inner_cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_SEED,
    )
    search = GridSearchCV(
        _make_model(alpha=alpha_grid[0]),
        param_grid={"clf__alpha": alpha_grid},
        scoring="f1_macro",
        cv=inner_cv,
        refit=True,
    )
    search.fit(
        texts.iloc[train_indices],
        target.iloc[train_indices],
        groups=groups.iloc[train_indices],
    )

    model = search.best_estimator_
    validation_text = texts.iloc[validation_indices]
    validation_target = target.iloc[validation_indices]
    predictions = model.predict(validation_text)
    validation_macro_f1 = f1_score(
        validation_target,
        predictions,
        labels=labels,
        average="macro",
        zero_division=0,
    )
    cv_scores = {
        float(alpha): float(score)
        for alpha, score in zip(
            search.cv_results_["param_clf__alpha"],
            search.cv_results_["mean_test_score"],
        )
    }

    print(f"Best alpha: {search.best_params_['clf__alpha']}")
    print("CV macro-F1 by alpha:")
    for alpha in alpha_grid:
        print(f"  {alpha:g}: {cv_scores[float(alpha)]:.4f}")
    print("\nValidation classification report:")
    print(
        classification_report(
            validation_target,
            predictions,
            labels=labels,
            target_names=labels,
            digits=4,
            zero_division=0,
        )
    )
    print(f"Validation macro-F1: {validation_macro_f1:.4f}")
    print(f"Confusion matrix (labels={labels}):")
    print(confusion_matrix(validation_target, predictions, labels=labels))

    metrics = {
        "best_alpha": float(search.best_params_["clf__alpha"]),
        "cv_scores": cv_scores,
        "validation_macro_f1": float(validation_macro_f1),
    }
    return model, metrics


def fit_final_model(train, alpha):
    """Fit the selected model on all labeled training rows and return it."""
    model = _make_model(alpha)
    model.fit(train["text"], train["label"])
    return model


# ---------------- Task 6: Predict ----------------
def write_predictions(test, predictions, path="predictions.csv"):
    pd.DataFrame({"tweet_id": test["tweet_id"], "label": predictions}).to_csv(path, index=False)
    print(f"Saved {len(test)} predictions to {path}")


if __name__ == "__main__":
    train, test = load_data()
    print(train.shape, test.shape)
    print(train["label"].value_counts())
    train = extract_info(train)
    print(train[["text", "hashtags"]].head())
    # TODO: continue the pipeline
