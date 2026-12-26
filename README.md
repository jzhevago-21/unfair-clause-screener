# Unfair Clause Screener

> Research demo, not legal advice.

## Question

Are potentially unfair contract clauses also linguistically unusual, or do you need examples of unfairness to find them?

The prediction, written before any results, is in [PREDICTION.md](PREDICTION.md).

## Results

<!-- findings:start -->
**In short: on this data, you need examples of unfairness to find unfair clauses. They do not stand out as unusual.**

- **The prediction was right.** Closeness to unfair beat distance from typical with both embeddings. With word2vec the AUC was 0.884 against 0.366, and with MiniLM it was 0.808 against 0.380.
- **Flagged clauses were, if anything, closer to the average clause than unflagged ones.** Both distance scores fall below 0.5. This fits the idea that unfair clauses are written to sound familiar, but it does not prove why they do.
- **The simple baseline beat every embedding score.** It reached an AUC of 0.974, and 95 of its top 100 clauses were flagged, against 74 for the best embedding score.
- **The embedding trained on contracts beat the pretrained one** on closeness to unfair.
<!-- findings:end -->

### All test clauses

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

How to read this:

- **AUC** is the chance that a randomly chosen flagged clause scores higher than a randomly chosen unflagged one. 1.0 is perfect, 0.5 is guessing, and below 0.5 means the ranking runs backwards.
- **Average precision** rewards putting flagged clauses near the top of the list. Guessing would score about the share of flagged clauses.
- **95% interval** shows how much the number might move with a different sample of clauses.

![AUC of every score](results/chart_overall.png)

Direct comparisons on the same clauses. If an interval does not include zero, the difference is unlikely to be luck:

<!-- comparisons:start -->
| Comparison | AUC difference (95% interval) |
|---|---|
| Closeness to unfair (word2vec) minus Distance from typical (word2vec) | +0.518 (+0.461 to +0.575) |
| Closeness to unfair (MiniLM) minus Distance from typical (MiniLM) | +0.428 (+0.364 to +0.494) |
| Closeness to unfair (MiniLM) minus Closeness to unfair (word2vec) | -0.076 (-0.113 to -0.040) |
| Baseline (TF-IDF + logistic regression) minus Closeness to unfair (word2vec) | +0.090 (+0.066 to +0.117) |
<!-- comparisons:end -->

### By type of unfairness

Each row compares that category's clauses with all unflagged test clauses. The embedding shown is the one that did best on validation. **Rows marked "small number" have fewer than 30 test clauses, so treat them as rough hints.** A clause can belong to more than one category.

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

All five scores by category, including how many reached the top 100, are in [results/test_by_category.csv](results/test_by_category.csv).

## My conclusions



## Data

- **Clauses:** the `unfair_tos` part of [LexGLUE](https://huggingface.co/datasets/coastalcph/lex_glue), which comes from Lippi et al. (2019). The clauses are sentences from the terms of service of online platforms, so they are **consumer contracts**.
- **Labels:** they came from the **dataset's legal experts**, not from this project. A clause is "flagged" if it has at least one of the eight unfairness labels. The experts marked clauses as *potentially* unfair, which is not a court's decision.
- **Extra text for word2vec:** the training part of LexGLUE's `ledgar`, 60,000 provisions from business contracts. Its own labels are not used.

Before anything else, clauses in train or validation that also appear in test were removed, and so were repeats within each split. Two clauses count as the same if they match after ignoring case, spaces and punctuation.

<!-- counts:start -->
| Split | Original | Removed: also in test | Removed: repeats | Final | Flagged |
|---|---|---|---|---|---|
| train | 5532 | 42 | 114 | 5376 | 617 (11.5%) |
| validation | 2275 | 10 | 13 | 2252 | 230 (10.2%) |
| test | 1607 | 0 | 8 | 1599 | 168 (10.5%) |
<!-- counts:end -->

## Method

1. **Turn each clause into numbers** ("embeddings"), in two ways:
   - **word2vec**, trained here on the LEDGAR text plus the unfair_tos training clauses, then averaged over the words of each clause.
   - **MiniLM** (`all-MiniLM-L6-v2`), a small pretrained language model, run locally.
2. **Score each clause**, in two ways:
   - **Distance from typical:** 1 minus the cosine similarity to the average training clause. It never sees a label.
   - **Closeness to unfair:** the average cosine similarity to the *k* most similar flagged training clauses.
3. **Baseline:** TF-IDF (counts of words, weighted by how rare they are) with logistic regression. It learns from both flagged and unflagged clauses.
4. **Choose settings on validation only.** That covers *k* (1, 5, 10 or 20), the baseline's settings and which embedding score counts as "best" for the mistakes file. Every setting tried is in [results/validation_tuning.csv](results/validation_tuning.csv) and the final choices are in [results/choices.json](results/choices.json).
5. **Commit, then run the test split.** `src/step4_test.py` refuses to run if the code or the choices have uncommitted changes. The git history shows the order: prediction, frozen choices, test results.

The intervals come from redrawing the test clauses at random 2,000 times. Random seeds are fixed.

## Limitations

- **English consumer terms from online platforms only.** The results may not carry over to other contracts, languages or countries.
- **Single sentences.** A clause may only be unfair, or fair, in the context of the whole contract.
- **"Unusual" has one narrow meaning here:** far from the average training clause. Very short fragments and headings also count as unusual by that measure. Other definitions could give other answers.
- **Clause length plays a part in the distance result.** Flagged clauses tend to be longer, and long clauses sit closer to the average. A check on validation, added after the test run, found that among clauses of 30 words or more the word2vec distance score is close to guessing, while the MiniLM one stays clearly below it ([results/extra_length_check.csv](results/extra_length_check.csv)). So "not unusual" is well supported, but "more typical than average" is less certain.
- **The baseline has an advantage.** It learns from unflagged clauses too, while closeness to unfair only sees flagged ones.
- **The intervals may be too narrow.** Clauses from the same company resemble each other, but the dataset does not say which contract each came from, so they are treated as independent.
- **Small categories** give very uncertain results.
- **Some overlap remains between validation and train.** 19 of the 2,252 validation clauses also appear in train, which could slightly favour a small *k*. No test clause appears in train or validation.
- **Two repeated training clauses had conflicting labels.** The first copy was kept.

## How to run

You need Python 3.13, git and about 7 GB of free disk space. In a terminal, inside this folder:

```
python3 -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_all.py
streamlit run app.py
```

`run_all.py` downloads the data and the pretrained model, repeats every step and rewrites `results/`. It takes a few minutes. The last line opens the demo in your browser. The demo needs the files that `run_all.py` creates, so run that first.

| File | What it is |
|---|---|
| `PREDICTION.md` | The prediction, committed before any results |
| `src/step1` to `step5` | The five steps, in order |
| `src/extra_length_check.py` | A check on clause length, added after the test run |
| `src/check_readme.py` | Checks this page's numbers against `results/` |
| `results/mistakes.csv` | 40 test mistakes, with a `my_notes` column to fill in |
| `app.py` | The demo |

## Sources and credits

- Lippi, M., Pałka, P., Contissa, G., Lagioia, F., Micklitz, H.-W., Sartor, G. and Torroni, P. (2019). CLAUDETTE: an automated detector of potentially unfair clauses in online terms of service. *Artificial Intelligence and Law*, 27, 117–139. https://doi.org/10.1007/s10506-018-9243-2
- Chalkidis, I., Jana, A., Hartung, D., Bommarito, M., Androutsopoulos, I., Katz, D. M. and Aletras, N. (2022). LexGLUE: A Benchmark Dataset for Legal Language Understanding in English. *Proceedings of ACL 2022*. https://aclanthology.org/2022.acl-long.297
- Tuggener, D., von Däniken, P., Peetz, T. and Cieliebak, M. (2020). LEDGAR: A Large-Scale Multilabel Corpus for Text Classification of Legal Provisions in Contracts. *Proceedings of LREC 2020*.

This project was built with Claude Code.
