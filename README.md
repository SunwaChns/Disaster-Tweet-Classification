# Disaster Tweet Classification: TF-IDF Baseline vs. Fine-tuned DistilBERT

A beginner NLP project that predicts whether a tweet is about a real disaster. I built a simple baseline first, then a fine-tuned DistilBERT model to compare it with. I also put a lot of effort into checking that the results can be trusted: removing duplicates, keeping the test set untouched until the end, and measuring how uncertain the scores are.

**Short result:** On a held-out test set, DistilBERT reached an F1 score of **0.775** on the disaster class, against **0.673** for the baseline. Both models find about the same number of real disasters, but DistilBERT makes far fewer false alarms (63 vs. 147). The label quality of the dataset limits how high any score can go (see Limitations).

## Task

Given the text of a tweet, predict `target`: 1 if it is about a real disaster, 0 if not. Because non-disaster tweets use disaster words in other ways (jokes, songs, prayers, metaphors), keywords alone are not enough.

## Data

- Source: Kaggle dataset [`vstepanenko/disaster-tweets`](https://www.kaggle.com/datasets/vstepanenko/disaster-tweets), which is described as being based on the data of the Kaggle competition "NLP with Disaster Tweets". The data is **not** included in this repository. Please check the dataset's terms on Kaggle.
- 11,370 tweets with columns `id`, `keyword`, `location`, `text`, `target`.
- Class balance: 9,256 non-disaster (81.4%) and 2,114 disaster (18.6%). Because of this imbalance, accuracy is a poor metric: a model that always answers "not a disaster" scores about 82% accuracy and finds no disasters at all.
- Only `text` is used as model input. `location` is missing in about 30% of rows and is messy free text, and `keyword` was left out to keep the task about the tweet itself.

## Method

1. **Exploration.** Checked size, missing values, class balance, tweet lengths, and read samples of tweets. Found that many tweets are cut off mid-sentence (they end in "…" followed by a link), and that having a URL is only a weak signal (46% of non-disaster tweets and 55% of disaster tweets contain one).
2. **Cleaning.** Unescaped HTML (`&gt;` and so on), removed URLs and the "…" truncation marker, and collapsed whitespace. Hashtags were kept.
3. **Deduplication.** Removed duplicate tweets by comparing the **cleaned** text, and dropped every copy of a tweet that appeared with both labels. See "A mistake I found and fixed" below. This took the data from 11,370 to 10,920 tweets.
4. **Split.** 70% train / 15% validation / 15% test (7,644 / 1,638 / 1,638), stratified so each part has the same share of disaster tweets (17.8%), with a fixed random seed. I checked that no tweet text appears in more than one part.
5. **Metrics.** F1 score on the disaster class (a balance of precision and recall), plus average precision, which summarizes the precision-recall trade-off across all thresholds.
6. **Baseline.** TF-IDF features (single words and word pairs, words must appear in at least 2 tweets) with logistic regression and balanced class weights. The vectorizer learned its vocabulary from the training set only.
7. **Fine-tuned model.** `distilbert-base-uncased` with a new classification layer, trained with the Hugging Face `Trainer`: learning rate 2e-5, batch size 32, maximum length 64 tokens, weight decay 0.01, up to 3 epochs, seed 42. No class weights were used. After each epoch the model was scored on the validation set, and the best epoch by validation average precision was kept (the saved checkpoint is from the end of epoch 2). The final model was trained on a CPU in Colab (about 98 minutes).
8. **Threshold choice.** Both models output a probability. I picked each model's cutoff using the **validation set only**: 0.4 for DistilBERT (F1 was nearly flat between 0.3 and 0.5, so I took the middle) and 0.5 for the baseline.
9. **Final test.** Scored the test set once, with the models and thresholds already fixed.
10. **Uncertainty.** A bootstrap (1,000 resamples of the test set, both models scored on the same resampled rows) gives a range for each F1 score and for the difference between them.

## Results (test set, 1,638 tweets, 291 of them disasters)

| | DistilBERT (threshold 0.4) | TF-IDF baseline (threshold 0.5) |
|---|---|---|
| F1, disaster class | **0.775** | 0.673 |
| Precision | **0.780** | 0.602 |
| Recall | 0.770 | 0.763 |
| Average precision | **0.850** | 0.792 |
| Accuracy | **0.921** | 0.868 |

Counts of tweets:

| | Disasters found | Disasters missed | False alarms |
|---|---|---|---|
| DistilBERT | 224 | 67 | 63 |
| Baseline | 222 | 69 | 147 |

Bootstrap, 95% ranges for F1:

| | Range |
|---|---|
| DistilBERT | 0.736 to 0.811 |
| Baseline | 0.632 to 0.716 |
| Difference (DistilBERT minus baseline) | 0.061 to 0.141 |

The range for the difference stays above zero, so DistilBERT's advantage is unlikely to be just luck in which tweets ended up in the test set. For comparison, on the validation set DistilBERT's F1 at the chosen threshold was 0.758 and its average precision 0.823, while the baseline's were 0.664 and 0.727. Both models scored a little higher on test than on validation, especially in average precision (the baseline went from 0.727 to 0.792). With only about 290 disaster tweets per set, differences of this size can come from which tweets landed in which set, so I would not read the test numbers as an improvement.

The main practical difference is precision: at these thresholds both models catch almost the same number of disasters, but the baseline raises more than twice as many false alarms.

## Error analysis

I read 16 randomly sampled validation mistakes (8 missed disasters and 8 false alarms, at threshold 0.4) of DistilBERT by hand. These 16 came from an earlier training run with the same settings, which was lost when my free GPU time ran out. The final model in the notebook makes different mistakes, so the tweets shown in the notebook are a different 16. In my own judgment of the earlier 16:

- 6 looked like **wrong labels** (for example, a tweet about watching a body bag on a TV show was labeled as a disaster).
- 4 were **ambiguous**, often because the tweet is cut off.
- 6 looked like real **model mistakes**: scary words in a joke, a personal story, or a medical case, and plain cold weather flagged as a disaster.

Labeling was also inconsistent: tweets about animals rescued from the Australian bush fires received different labels in different rows. This is a small sample, so it is a rough impression, not a measured error rate.

## A mistake I found and fixed

I first removed duplicates by comparing raw tweet text, which removed 147 repeated rows, and then split the data. When reading the baseline's mistakes, I noticed the same tweet twice with different links. Every tweet has a unique shortened link, so copies that differed only in the link slipped through. Comparing the **cleaned** text instead found **291 more** duplicates on top of the 147 already removed, and 10 more texts that carried both labels. It also showed that 47 texts appeared in both train and validation, and 51 in both train and test. I rebuilt the pipeline in the order clean, deduplicate, split, and re-ran everything. Scores barely changed, but the evaluation is now clean, and a check that passes on raw text does not prove the same for cleaned text.

## Limitations

- **Label quality.** Labels are inconsistent, which caps achievable scores. Some "mistakes" are probably the labels' fault.
- **Cut-off tweets.** Many tweets are truncated, so the model (and I) sometimes cannot see the evidence.
- **Same events in every split.** The split is random, so events like the Australian bush fires and the Taal volcano appear in training and test. The scores show how well the model handles familiar kinds of events. They do not show how it would do on a brand-new disaster, which I did not test.
- **Small test set.** Only 291 disaster tweets, so scores are fuzzy (see the bootstrap ranges). The bootstrap only covers luck in which tweets were chosen, not label noise or the issue above.
- **Baseline not tuned.** It uses default settings plus class weights. A tuned baseline could narrow the gap.
- **Little repetition.** One split, and no systematic repeats over several seeds. The model was trained twice with the same settings (the first run was lost), and its validation F1 at threshold 0.4 differed by less than 0.01, which gives a rough idea of run-to-run variation.
- **Near-duplicates.** Only exact duplicates after cleaning were removed. Slightly reworded copies may remain.
- **Not a real alert system.** The model reads text only. It does not check facts, time, or location.

## What I learned

- Read real examples of the data and labels **before** choosing a model.
- Remove duplicates before splitting, and do it on the cleaned text.
- Anything that learns from data (such as the TF-IDF vocabulary) must be fit on the training set only.
- Use the validation set for all choices (epoch, threshold) and touch the test set once.
- Accuracy can look good while a model is useless on the rare class. Compare against a do-nothing baseline.
- A threshold moves a model along the precision/recall trade-off. Where to put it depends on which mistake costs more.
- Report uncertainty, and say what the numbers do not cover.
- Save trained models to permanent storage right after training.

## What I would do next

- Audit labels: hand-label a random sample of 100 tweets without looking at `target` and measure how often I disagree with it.
- Split by event or by time, to test on disasters the model has not seen.
- Tune the baseline, and try other seeds and a larger model.
- Look at confident mistakes in more detail, and consider relabeling or filtering questionable examples.

## How to reproduce

Run in Google Colab with Python, pandas, scikit-learn, Hugging Face `transformers` and PyTorch.

1. Download the dataset with `kagglehub.dataset_download("vstepanenko/disaster-tweets")`.
2. Clean the text, deduplicate, and split with `random_state=42`, as described above.
3. Fit the TF-IDF baseline on the training split.
4. Fine-tune `distilbert-base-uncased` with the settings listed above.
5. Choose thresholds on validation, then score the test set once.

The notebook is at: `[add link]`. The trained model is not included in this repository.

## Credits

Dataset: `vstepanenko/disaster-tweets` on Kaggle, based on the "NLP with Disaster Tweets" competition data. Model: `distilbert-base-uncased` from Hugging Face.
