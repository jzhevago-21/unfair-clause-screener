"""Demo: paste a clause and see how it scores. Start it with: streamlit run app.py"""
import json
import sys
from pathlib import Path

import numpy as np
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from common import (EMBEDDINGS, LABEL_SEPARATOR, RESULTS, closeness_to_unfair,  # noqa: E402
                    distance_from_typical, load_embedder, load_split, load_vectors, unit)

NAMES = {"minilm": "MiniLM (pretrained)", "word2vec": "word2vec (trained on contracts)"}


@st.cache_resource
def load(name):
    train = load_split("train")
    vectors = load_vectors(name, "train")
    flagged = vectors[train["flagged"].to_numpy()]
    k = json.loads((RESULTS / "choices.json").read_text())["k"][name]
    reference = load_vectors(name, "validation")
    return {"embed": load_embedder(name), "train": train, "vectors": vectors, "flagged": flagged, "k": k,
            "distances": distance_from_typical(reference, vectors),
            "closenesses": closeness_to_unfair(reference, flagged, k)}


def percentile(value, reference):
    return 100 * np.mean(reference < value)


st.set_page_config(page_title="Unfair Clause Screener")
st.title("Unfair Clause Screener")
st.warning("Research demo, not legal advice")

best = json.loads((RESULTS / "choices.json").read_text())["best_embedding_score"].split("_")[0]
name = st.sidebar.radio("Embedding", EMBEDDINGS, index=EMBEDDINGS.index(best), format_func=NAMES.get,
                        help="How the clause is turned into numbers. The default did best on validation.")
clause = st.text_area("Paste one clause from a consumer contract (English)", height=140)

if st.button("Check clause", type="primary"):
    data = load(name)
    vector = data["embed"]([clause])
    if not clause.strip():
        st.info("Paste a clause first.")
    elif not np.any(vector):
        st.info("None of these words are known to this embedding, so it cannot score the clause.")
    else:
        distance = percentile(distance_from_typical(vector, data["vectors"])[0], data["distances"])
        closeness = percentile(closeness_to_unfair(vector, data["flagged"], data["k"])[0], data["closenesses"])
        left, right = st.columns(2)
        left.metric("Distance from typical", f"{distance:.0f} / 100")
        left.caption("How unusual the wording is. Uses no examples of unfairness.")
        right.metric("Closeness to unfair", f"{closeness:.0f} / 100")
        right.caption("How much it resembles clauses that experts flagged.")
        st.caption(f"These are percentiles: 80 means higher than 80% of the {len(data['distances'])} "
                   "validation clauses. They are not the chance that a clause is unfair.")

        st.subheader("Most similar training clauses")
        similarity = (unit(data["vectors"]) @ unit(vector).T).ravel()
        for i in np.argsort(-similarity)[:3]:
            row = data["train"].iloc[i]
            with st.container(border=True):
                st.text(row["text"])
                labels = row["labels"].replace(LABEL_SEPARATOR, ", ")
                st.markdown(f"**Flagged:** {labels}" if labels else "**Not flagged**")
                st.caption(f"Similarity {similarity[i]:.2f}")
