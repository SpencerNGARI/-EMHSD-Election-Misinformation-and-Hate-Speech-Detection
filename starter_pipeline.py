"""
SDS 2402 Capstone - Starter pipeline
=====================================
Fill in every TODO. Keep the function names so your code is easy to mark.
Run:  python starter_pipeline.py
Install: pip install pandas numpy scikit-learn matplotlib vaderSentiment
"""
import re
import emoji
import pandas as pd
from pathlib import Path

_RT_PREFIX_RE = re.compile(r"^\s*RT\b\s*@\w+:?\s*", re.IGNORECASE)
_URL_RE = re.compile(
    r"\[[^\]]*\]\(\s*[^)\s]+\s*\)|https?://\S*[^\s!?.,;:)\]}]+|www\.\S*[^\s!?.,;:)\]}]+|(?<![\w@])(?:[a-z0-9-]+\.)+[a-z]{2,}/\S*[^\s!?.,;:)\]}]+",
    re.IGNORECASE,
)
_MENTION_RE = re.compile(r"@\w+")
_HASHTAG_RE = re.compile(r"#(\w+)")
_ELONGATION_RE = re.compile(r"([^\W\d_])\1{2,}")
_QUOTE_RE = re.compile(r"""["“”„‟]|(?<!\w)['‘’‚‛]|['‘’‚‛](?!\w)""")
_WHITESPACE_RE = re.compile(r"\s+")

DATA = Path(__file__).parent / "data"
LEX = Path(__file__).parent / "lexicons" / "election_lexicon.csv"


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
    """Normalize tweet text while retaining linguistic and social-media signals."""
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

    # Remove quote marks but retain internal apostrophes such as the one in "don't".
    text = _QUOTE_RE.sub("", text)

    # Normalize spacing so token counts do not depend on original whitespace.
    return _WHITESPACE_RE.sub(" ", text).strip()


# ---------------- Task 3: Features ----------------
def build_features(train_text, test_text):
    """TODO: return (X_train, X_test, vectorizer) using BoW and/or TF-IDF with n-grams.
    Fit the vectoriser on TRAINING text only."""
    raise NotImplementedError


def lexicon_features(texts):
    """TODO: count hate_cue, misinfo_cue, debunk_cue and counter_cue terms from the lexicon file."""
    raise NotImplementedError


# ---------------- Task 4-5: Model and evaluate ----------------
def train_and_evaluate(train):
    """TODO: split train into train/validation (stratified), train MultinomialNB,
    tune alpha with cross-validation, compare with one other model,
    and print a classification report and confusion matrix."""
    raise NotImplementedError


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
