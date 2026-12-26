"""Step 5. Draw the charts, list the mistakes and copy the numbers into the README.

Everything here is read from the files in results/. Nothing is typed in by hand.
"""
import json

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import RESULTS, ROOT  # noqa: E402

NAMES = {
    "word2vec_distance": "Distance from typical (word2vec)",
    "word2vec_closeness": "Closeness to unfair (word2vec)",
    "minilm_distance": "Distance from typical (MiniLM)",
    "minilm_closeness": "Closeness to unfair (MiniLM)",
    "tfidf_logistic": "Baseline (TF-IDF + logistic regression)",
}
KIND = {"distance": "Distance from typical", "closeness": "Closeness to unfair", "logistic": "Baseline"}
COLOUR = {"distance": "#257de0", "closeness": "#f47230", "logistic": "#00b894"}
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": INK, "svg.hashsalt": "fixed"})


def kind(score):
    return score.split("_")[1]


def style(ax, title, subtitle):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.axvline(0.5, color=MUTED, linewidth=1.2, linestyle=(0, (4, 3)))
    ax.annotate("guessing", (0.5, 1), xycoords=("data", "axes fraction"), xytext=(0, 4),
                textcoords="offset points", ha="center", color=MUTED, fontsize=9)
    ax.set_title(f"{title}\n", loc="left", fontsize=14, fontweight="bold", pad=22, x=0)
    ax.annotate(subtitle, (0, 1), xycoords="axes fraction", xytext=(0, 24),
                textcoords="offset points", color=MUTED, fontsize=10)


def chart_overall(overall):
    table = overall.sort_values("auc").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for i, row in table.iterrows():
        colour = COLOUR[kind(row["score"])]
        ax.plot([row["auc_low"], row["auc_high"]], [i, i], color=colour, linewidth=2)
        ax.plot(row["auc"], i, "o", markersize=10, color=colour, markeredgecolor="white", markeredgewidth=2)
        ax.annotate(f"{row['auc']:.3f}", (row["auc"], i), xytext=(0, 9), textcoords="offset points",
                    ha="center", fontsize=10)
    ax.set_yticks(range(len(table)), [NAMES[s] for s in table["score"]])
    ax.set_ylim(-0.6, len(table) - 0.3)
    ax.set_xlim(min(0.4, table["auc_low"].min() - 0.03), 1.0)
    ax.set_xlabel("AUC on the test clauses (1.0 = perfect ranking)")
    style(ax, "How well each score finds flagged clauses", "Dot = result, line = 95% interval")
    fig.savefig(RESULTS / "chart_overall.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def chart_categories(categories, best):
    embedding = best.split("_")[0]
    shown = [f"{embedding}_distance", f"{embedding}_closeness", "tfidf_logistic"]
    table = categories.dropna(subset=["auc"]) if "auc" in categories else categories
    order = table.drop_duplicates("category").sort_values("clauses")
    fig, ax = plt.subplots(figsize=(10, 6.4))
    for offset, score in zip((0.22, 0, -0.22), shown):
        rows = table[table["score"] == score].set_index("category").loc[order["category"]]
        at = [i + offset for i in range(len(rows))]
        ax.hlines(at, rows["auc_low"], rows["auc_high"], color=COLOUR[kind(score)], linewidth=2)
        ax.plot(rows["auc"], at, "o", markersize=9, color=COLOUR[kind(score)],
                markeredgecolor="white", markeredgewidth=1.5, label=KIND[kind(score)])
    ticks = [f"{c} ({n}{', small' if isinstance(w, str) and w else ''})"
             for c, n, w in zip(order["category"], order["clauses"], order["warning"])]
    ax.set_yticks(range(len(order)), ticks)
    ax.set_xlim(max(0, table["auc_low"].min() - 0.03), 1.01)
    ax.set_xlabel("AUC: this category's clauses against all unflagged test clauses")
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.12), ncol=3, frameon=False)
    label = {"minilm": "MiniLM", "word2vec": "word2vec"}[embedding]
    style(ax, "Results by type of unfairness",
          f"{label} embedding. Brackets show the number of test clauses. Line = 95% interval")
    fig.savefig(RESULTS / "chart_by_category.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_mistakes(best):
    """The 20 flagged clauses ranked lowest and the 20 unflagged clauses ranked highest."""
    path = RESULTS / "mistakes.csv"
    df = pd.read_csv(RESULTS / "test_scores.csv", keep_default_na=False)
    df["rank"] = df[best].rank(ascending=False, method="first").astype(int)
    low = df[df["flagged"]].nlargest(20, "rank").assign(mistake="flagged but ranked low")
    high = df[~df["flagged"]].nsmallest(20, "rank").assign(mistake="not flagged but ranked high")
    out = pd.concat([low, high])
    out["out_of"], out["score_used"], out["my_notes"] = len(df), best, ""
    out = out.rename(columns={best: "score", "row": "test_row"})
    out = out[["mistake", "rank", "out_of", "score_used", "score", "labels", "text", "test_row", "my_notes"]]
    if path.exists():  # never wipe notes Juliana has already written
        old = pd.read_csv(path, keep_default_na=False).set_index("test_row")["my_notes"]
        out["my_notes"] = out["test_row"].map(old).fillna("")
    out.to_csv(path, index=False)


def readme_tables(overall, comparisons, categories, choices, counts):
    blocks = {}
    lines = ["| Split | Original | Removed: also in test | Removed: repeats | Final | Flagged |",
             "|---|---|---|---|---|---|"]
    for r in counts.to_dict("records"):
        lines.append(f"| {r['split']} | {r['original']} | {r['removed_also_in_test']} | {r['removed_repeats']} "
                     f"| {r['final']} | {r['flagged_final']} ({r['flagged_share']:.1%}) |")
    blocks["counts"] = lines

    first = overall.iloc[0]
    lines = [f"The test split has {first['clauses']} clauses, of which {first['flagged']} "
             f"({first['flagged_share']:.1%}) are flagged. Picking 100 at random would find about "
             f"{100 * first['flagged_share']:.0f}.", "",
             "| Score | AUC (95% interval) | Average precision | Flagged in top 100 |", "|---|---|---|---|"]
    for r in overall.sort_values("auc", ascending=False).to_dict("records"):
        lines.append(f"| {NAMES[r['score']]} | {r['auc']:.3f} ({r['auc_low']:.3f} to {r['auc_high']:.3f}) "
                     f"| {r['average_precision']:.3f} | {r['flagged_in_top_100']} |")
    blocks["overall"] = lines

    lines = ["| Comparison | AUC difference (95% interval) |", "|---|---|"]
    for r in comparisons.to_dict("records"):
        lines.append(f"| {NAMES[r['first']]} minus {NAMES[r['second']]} | {r['auc_difference']:+.3f} "
                     f"({r['difference_low']:+.3f} to {r['difference_high']:+.3f}) |")
    blocks["comparisons"] = lines

    embedding = choices["best_embedding_score"].split("_")[0]
    shown = [f"{embedding}_distance", f"{embedding}_closeness", "tfidf_logistic"]
    lines = ["| Category | Test clauses | " + " | ".join(NAMES[s] for s in shown) + " | Warning |",
             "|---|---|---|---|---|---|"]
    order = categories.drop_duplicates("category").sort_values("clauses", ascending=False)
    for r in order.to_dict("records"):
        cells = categories[categories["category"] == r["category"]].set_index("score")
        cells = [f"{cells.loc[s, 'auc']:.3f} ({cells.loc[s, 'auc_low']:.3f} to {cells.loc[s, 'auc_high']:.3f})"
                 for s in shown]
        warning = "small number" if isinstance(r["warning"], str) and r["warning"] else ""
        lines.append(f"| {r['category']} | {r['clauses']} | {' | '.join(cells)} | {warning} |")
    blocks["categories"] = lines
    return {name: "\n".join(lines) for name, lines in blocks.items()}


def fill_readme(blocks):
    path = ROOT / "README.md"
    text = path.read_text()
    for name, block in blocks.items():
        start, end = f"<!-- {name}:start -->", f"<!-- {name}:end -->"
        before, rest = text.split(start)
        text = f"{before}{start}\n{block}\n{end}{rest.split(end)[1]}"
    path.write_text(text)


def main():
    choices = json.loads((RESULTS / "choices.json").read_text())
    overall = pd.read_csv(RESULTS / "test_overall.csv")
    comparisons = pd.read_csv(RESULTS / "test_comparisons.csv")
    categories = pd.read_csv(RESULTS / "test_by_category.csv")
    counts = pd.read_csv(RESULTS / "data_counts.csv")
    chart_overall(overall)
    chart_categories(categories, choices["best_embedding_score"])
    write_mistakes(choices["best_embedding_score"])
    fill_readme(readme_tables(overall, comparisons, categories, choices, counts))
    print("Charts, mistakes.csv and README tables written.")


if __name__ == "__main__":
    main()
