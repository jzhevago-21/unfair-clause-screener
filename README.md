# Are potentially unfair contract clauses also linguistically unusual, or do you need examples of unfairness to find them?

**Unfair Clause Screener.** Research demo, not legal advice.

## Findings

<!-- findings:start -->
**On this data, you need examples. Unfair clauses do not stand out as unusual.**

- **[The prediction](PREDICTION.md), written before any results, was right.** Closeness to known unfair clauses beat distance from typical wording: 0.884 against 0.366 with word2vec, and 0.808 against 0.380 with MiniLM.
- **Unfair clauses looked slightly more typical than the rest**, not less. Part of this is because they tend to be longer ([check](results/extra_length_check.csv)).
- **A simple word-based baseline beat both.** It scored 0.974, and 95 of its top 100 clauses were flagged, against 74 for the best embedding score.
<!-- findings:end -->

<!-- overall:start -->
The test split has 1599 clauses, of which 168 (10.5%) are flagged. Picking 100 at random would find about 11.

| Score | AUC (95% interval) | Average precision | Flagged in top 100 |
|---|---|---|---|
| Baseline (TF-IDF + logistic regression) | 0.974 (0.964 to 0.983) | 0.878 | 95 |
| Closeness to unfair (word2vec) | 0.884 (0.857 to 0.910) | 0.588 | 74 |
| Closeness to unfair (MiniLM) | 0.808 (0.776 to 0.840) | 0.407 | 46 |
| Distance from typical (MiniLM) | 0.380 (0.337 to 0.421) | 0.079 | 2 |
| Distance from typical (word2vec) | 0.366 (0.324 to 0.408) | 0.076 | 0 |
<!-- overall:end -->

AUC is the chance that a flagged clause scores higher than an unflagged one: 1.0 is perfect, 0.5 is guessing, and below 0.5 means the ranking runs backwards.

![AUC of every score](results/chart_overall.png)

### By type of unfairness

Each type is compared with all unflagged test clauses. Rows marked "small number" have fewer than 30 clauses, so treat them as rough hints.

<!-- categories:start -->
| Category | Test clauses | Distance from typical (word2vec) | Closeness to unfair (word2vec) | Baseline (TF-IDF + logistic regression) | Warning |
|---|---|---|---|---|---|
| Limitation of liability | 37 | 0.236 (0.168 to 0.313) | 0.943 (0.905 to 0.974) | 0.965 (0.938 to 0.985) |  |
| Unilateral termination | 37 | 0.348 (0.276 to 0.425) | 0.817 (0.752 to 0.877) | 0.981 (0.962 to 0.994) |  |
| Unilateral change | 36 | 0.471 (0.389 to 0.552) | 0.769 (0.697 to 0.840) | 0.963 (0.931 to 0.988) |  |
| Contract by using | 23 | 0.236 (0.157 to 0.324) | 0.929 (0.891 to 0.963) | 0.979 (0.958 to 0.995) | small number |
| Jurisdiction | 16 | 0.609 (0.503 to 0.698) | 0.939 (0.874 to 0.985) | 0.979 (0.966 to 0.990) | small number |
| Choice of law | 13 | 0.578 (0.475 to 0.683) | 0.971 (0.931 to 0.993) | 0.999 (0.997 to 1.000) | small number |
| Content removal | 12 | 0.244 (0.150 to 0.345) | 0.933 (0.884 to 0.972) | 0.990 (0.980 to 0.997) | small number |
| Arbitration | 7 | 0.294 (0.153 to 0.443) | 0.966 (0.925 to 0.993) | 0.990 (0.979 to 0.998) | small number |
<!-- categories:end -->

![AUC by category](results/chart_by_category.png)

## My conclusions

In this dataset, potentially unfair clauses did not give themselves away by sounding strange. That fits my expectation that framers choose language that reads smoothly and feels familiar, although these results cannot show intent. Wording did help to find such clauses, but only once a method had learned from examples labelled by experts.

This is one small study of consumer terms, so I see the implications for legal tech as cautious ones:

- **Unusual language is not a warning sign to rely on.** Looking only for odd wording would have missed most of the flagged clauses here. A clause that sounds normal is not necessarily fair.
- **One-sided terms can sound fair or shared.** When I read through 40 of the mistakes made by the best embedding score, some of the missed clauses used mutual wording, such as "we can each end this contract", "both you and linkedin may terminate" and "terminate these terms with you". This is my own reading of a few examples, not something I tested.
- **A flag is a reason to read, not a verdict.** Even the best method had 5 false alarms in its top 100, and the best embedding score had 26. A clause that is not flagged has not been cleared either.
- **Diligent checking stays with people.** Tools like this may help decide what to read first, but judging fairness still needs someone to read the clause in the context of the whole contract and the applicable law.

## Method

1. **Data.** Clauses come from the `unfair_tos` part of LexGLUE: sentences from online platforms' terms of service, which are consumer contracts. The dataset's legal experts labelled them. A clause is "flagged" if it has at least one of eight unfairness labels.
2. **Cleaning.** Train and validation clauses that also appear in test were removed, and so were repeats within each split.
3. **Embeddings.** Each clause is turned into numbers in two ways: word2vec, trained on LEDGAR business contracts plus the training clauses, and MiniLM (`all-MiniLM-L6-v2`), a small pretrained language model.
4. **Scores.** *Distance from typical* measures how far a clause is from the average training clause and uses no labels. *Closeness to unfair* is its average similarity to the *k* nearest flagged training clauses.
5. **Baseline.** TF-IDF (weighted word counts) with logistic regression.
6. **Fair test.** Every setting was [chosen on validation](results/validation_tuning.csv) and committed before the test split was run. A second run from a clean start gave identical results. Intervals come from 2,000 random redraws of the test clauses.

<!-- counts:start -->
| Split | Original | Removed: also in test | Removed: repeats | Final | Flagged |
|---|---|---|---|---|---|
| train | 5532 | 42 | 114 | 5376 | 617 (11.5%) |
| validation | 2275 | 10 | 13 | 2252 | 230 (10.2%) |
| test | 1607 | 0 | 8 | 1599 | 168 (10.5%) |
<!-- counts:end -->

## Limitations

- English terms of service only, judged one sentence at a time. "Flagged" means potentially unfair, not ruled unfair by a court.
- "Unusual" has one narrow meaning here: far from the average training clause.
- The baseline also learns from unflagged clauses, which closeness to unfair does not.
- Intervals may be too narrow, because clauses from the same company resemble each other.
- 19 validation clauses also appear in train, which could slightly favour a small *k*. None appear in test.

## How to run

You need Python 3.13, git and about 7 GB of free disk space.

```
python3 -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_all.py                # downloads the data and repeats every step
streamlit run app.py             # opens the demo
```

All tables are in [results/](results), including [40 test mistakes](results/mistakes.csv) with my notes on why each may have gone wrong.

## Sources

- Lippi et al. (2019). [CLAUDETTE: an automated detector of potentially unfair clauses in online terms of service](https://doi.org/10.1007/s10506-018-9243-2). *Artificial Intelligence and Law*, 27, 117–139.
- Chalkidis et al. (2022). [LexGLUE: A Benchmark Dataset for Legal Language Understanding in English](https://aclanthology.org/2022.acl-long.297). *ACL 2022*. Dataset: [coastalcph/lex_glue](https://huggingface.co/datasets/coastalcph/lex_glue).
- Tuggener et al. (2020). LEDGAR: A Large-Scale Multilabel Corpus for Text Classification of Legal Provisions in Contracts. *LREC 2020*.

Built with Claude Code.
