# SDS 2402 Capstone: Election Tweets Dataset

Synthetic tweets from a hypothetical Kenyan election campaign. **All parties, candidates, communities, places, accounts and claims are fictional.** The data contains examples of misinformation and hate speech created for teaching. Do not share individual tweets outside this course.

## Folder contents

| File | What it is |
|---|---|
| `data/tweets_train.csv` | 1,600 labelled tweets for training and validation |
| `data/tweets_test.csv` | 400 unlabelled tweets; you predict their labels |
| `lexicons/election_lexicon.csv` | Cue words (hate, misinformation, debunk, counter-speech) with weights, for lexicon features |
| `sample_submission.csv` | The exact format your predictions file must follow |
| `starter_pipeline.py` | Skeleton code with TODOs; keep the function names |

## Columns

| Column | Description |
|---|---|
| `tweet_id` | Unique ID |
| `created_at` | Date and time posted (June to August 2027) |
| `username` | Posting account |
| `user_followers` | Follower count of the account |
| `user_location` | Self-reported location (may be blank) |
| `retweets`, `likes` | Engagement counts |
| `text` | Tweet text (English, Swahili and Sheng, with emojis, hashtags, links and typos) |
| `label` | Train only: `normal`, `misinformation` or `hate_speech` |

## Labels

- **misinformation**: asserts a false claim about the election or voting process as true.
- **hate_speech**: attacks, demeans or calls for exclusion of people because of their community, region or ethnicity.
- **normal**: everything else, including harsh criticism of candidates, fact-checks that quote false claims, counter-speech that quotes hateful posts, and genuine questions about rumours.

About 3% of labels reflect annotator disagreement, as in real data.

## Quick start

```bash
pip install pandas numpy scikit-learn matplotlib vaderSentiment
python starter_pipeline.py
```

## Instructions

1. **Explore and extract**: label balance, duplicates and retweets, top hashtags and accounts, engagement by label, VADER sentiment per candidate.
2. **Preprocess**: build a `clean_text()` function suited to tweets. Justify what you keep and remove.
3. **Features**: BoW and TF-IDF (with n-grams), plus lexicon features from `election_lexicon.csv`.
4. **Model**: Multinomial Naive Bayes with tuned `alpha` (required), and at least one comparison model.
5. **Evaluate** on a stratified validation split: per-class precision, recall, F1, macro-F1 and a confusion matrix. Analyse at least 10 errors.
6. **Predict** the test set and save `predictions.csv` in the format of `sample_submission.csv`.
7. **Reflect** on the ethics of automatically flagging political speech.

Full details and the marking rubric are in the project specification.

## Submit

`predictions.csv`, your code (`.py` or `.ipynb`), and a report of no more than 6 pages (PDF).
