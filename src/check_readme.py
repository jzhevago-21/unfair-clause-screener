"""Check that every number in the README's results tables matches the results files."""
import json
import re

import pandas as pd

from common import RESULTS, ROOT
from step5_report import NAMES

README = (ROOT / "README.md").read_text()


def table(name):
    block = README.split(f"<!-- {name}:start -->")[1].split(f"<!-- {name}:end -->")[0]
    rows = [[c.strip() for c in line.strip("|").split("|")] for line in block.splitlines() if line.startswith("|")]
    return rows[2:]


def numbers(text):
    return [float(n) for n in re.findall(r"[-+]?\d+\.?\d*", text)]


def main():
    checked = 0

    def same(shown, expected, where):
        nonlocal checked
        assert len(shown) == len(expected), where
        for a, b in zip(shown, expected):
            assert abs(a - b) < 0.00051, f"{where}: README says {a}, results file says {b}"
            checked += 1

    overall = pd.read_csv(RESULTS / "test_overall.csv").set_index("score")
    code = {v: k for k, v in NAMES.items()}
    rows = table("overall")
    assert len(rows) == len(overall)
    for name, auc, precision, top in rows:
        r = overall.loc[code[name]]
        same(numbers(auc) + numbers(precision) + numbers(top),
             [r.auc, r.auc_low, r.auc_high, r.average_precision, r.flagged_in_top_100], name)

    pairs = pd.read_csv(RESULTS / "test_comparisons.csv")
    rows = table("comparisons")
    assert len(rows) == len(pairs)
    for (_, shown), r in zip(rows, pairs.itertuples()):
        same(numbers(shown), [r.auc_difference, r.difference_low, r.difference_high], r.first)

    categories = pd.read_csv(RESULTS / "test_by_category.csv").set_index(["category", "score"])
    embedding = json.loads((RESULTS / "choices.json").read_text())["best_embedding_score"].split("_")[0]
    scores = [f"{embedding}_distance", f"{embedding}_closeness", "tfidf_logistic"]
    for category, n, *cells, _ in table("categories"):
        for score, cell in zip(scores, cells):
            r = categories.loc[(category, score)]
            same([float(n)] + numbers(cell), [r.clauses, r.auc, r.auc_low, r.auc_high], category)

    counts = pd.read_csv(RESULTS / "data_counts.csv").set_index("split")
    for split, *cells in table("counts"):
        r = counts.loc[split]
        same(numbers(" ".join(cells)), [r.original, r.removed_also_in_test, r.removed_repeats, r.final,
                                        r.flagged_final, round(100 * r.flagged_share, 1)], split)
    # Every decimal in the written summary must be a rounded value from the results file.
    findings = README.split("<!-- findings:start -->")[1].split("<!-- findings:end -->")[0]
    known = {f"{v:.3f}" for v in overall["auc"]} | {"0.5"}
    for shown in re.findall(r"\d+\.\d+", findings):
        assert shown in known, f"summary: {shown} is not in the results file"
        checked += 1
    best = json.loads((RESULTS / "choices.json").read_text())["best_embedding_score"]
    for score in ("tfidf_logistic", best):
        assert re.search(rf"\b{overall.loc[score, 'flagged_in_top_100']}\b", findings), score
        checked += 1
    print(f"README check passed: {checked} numbers match the results files.")


if __name__ == "__main__":
    main()
