"""Phase 4: find the topics MPs talk about, across Hindi and English.

    python -m src.nlp.topics embed     # passages + multilingual embeddings (slow step, cached)
    python -m src.nlp.topics fit       # BERTopic on the cached embeddings, results to Postgres
    python -m src.nlp.topics all       # both

Why these choices:
  * paraphrase-multilingual-MiniLM-L12-v2 maps Hindi and English sentences into one
    vector space, so "किसानों की आय" and "farmers' income" land close together and
    end up in the same topic. It is small (~470 MB) and runs fine on a laptop.
  * Embeddings are cached in data/models/, so the topic step can be re-tuned without
    re-embedding.
  * Each speech gets the topic most of its words fall in; every passage keeps its own
    topic too, for finer-grained trends.
"""
from __future__ import annotations

import argparse
import collections
import json
import logging
import re
from pathlib import Path

import numpy as np
import psycopg

from src import config
from src.nlp.passages import PASSAGE_SQL, split_passages
from src.nlp.textproc import STOP_WORDS, invalid_share, mostly_hindi, repair_devanagari, tokenize, usable

log = logging.getLogger("topics")
MODEL_DIR = config.DATA_DIR / "models"
PASSAGES = MODEL_DIR / "passages.jsonl"
EMBEDDINGS = MODEL_DIR / "embeddings.npy"
EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
SCHEMA = Path(__file__).resolve().parents[2] / "sql" / "schema.sql"


# ---------------------------------------------------------------- step 1: embed
def build_passages(dsn: str, min_words: int = 40) -> list[dict]:
    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        cur.execute(PASSAGE_SQL, {"min_words": min_words})
        rows = cur.fetchall()
    by_debate = collections.defaultdict(list)
    for _, debate_id, text in rows:
        by_debate[debate_id].append(text)
    garbled_debates = {d for d, texts in by_debate.items() if invalid_share(texts) > 0.01}
    log.info("%d of %d debates have garbled Hindi; their Hindi passages are left out",
             len(garbled_debates), len(by_debate))

    out, skipped = [], collections.Counter()
    for speech_id, debate_id, text in rows:
        for p in split_passages(speech_id, repair_devanagari(text), min_words=min_words):
            if not usable(p.text):  # OCR junk or Hindi too garbled to read: would form fake topics
                skipped["unreadable"] += 1
            elif debate_id in garbled_debates and mostly_hindi(p.text):
                skipped["garbled debate"] += 1
            else:
                out.append({"speech_id": p.speech_id, "idx": p.idx, "words": p.words, "text": p.text})
    log.info("%d speeches -> %d passages; left out: %s", len(rows), len(out), dict(skipped))
    return out


def embed(dsn: str, batch_size: int = 64, model_name: str = EMBED_MODEL) -> None:
    from sentence_transformers import SentenceTransformer

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    passages = build_passages(dsn)
    with open(PASSAGES, "w", encoding="utf-8") as fh:
        for p in passages:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")

    model = SentenceTransformer(model_name)
    model.max_seq_length = 256  # ~150 words of Hindi/English fits in 256 word pieces
    log.info("Embedding %d passages with %s on %s", len(passages), model_name, model.device)
    vecs = model.encode([p["text"] for p in passages], batch_size=batch_size,
                        show_progress_bar=True, normalize_embeddings=True)
    np.save(EMBEDDINGS, vecs.astype(np.float32))
    log.info("Saved %s %s", EMBEDDINGS, vecs.shape)


# ---------------------------------------------------------------- step 2: topics
def make_topic_model(n_docs: int, seed: int = 42, embedding_model=None):
    from bertopic import BERTopic
    from bertopic.representation import MaximalMarginalRelevance
    from hdbscan import HDBSCAN
    from sklearn.feature_extraction.text import CountVectorizer
    from umap import UMAP

    min_cluster = max(15, n_docs // 600)  # ~100 for 60k passages
    vectorizer = CountVectorizer(
        tokenizer=tokenize, token_pattern=None, lowercase=False, stop_words=STOP_WORDS,
        ngram_range=(1, 2), min_df=min(5, max(1, n_docs // 1000)), max_df=0.5,
    )
    return BERTopic(
        # With the default language="english", BERTopic strips every non-Latin character
        # before counting words, which would silently delete all the Hindi.
        language="multilingual",
        embedding_model=embedding_model,
        umap_model=UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=seed),
        hdbscan_model=HDBSCAN(min_cluster_size=min_cluster, min_samples=10, metric="euclidean",
                              cluster_selection_method="eom", prediction_data=True),
        vectorizer_model=vectorizer,
        representation_model=MaximalMarginalRelevance(diversity=0.3),
        top_n_words=30,  # trimmed to a bilingual shortlist by bilingual_words()
        calculate_probabilities=False,
    )


def bilingual_words(pairs, n_each: int = 6) -> list[str]:
    """Top words of a topic, taking up to n_each from each script, interleaved by rank.

    Without this, whichever language dominates a topic fills every slot and the other
    disappears from its label.
    """
    hi = [w for w, _ in pairs if re.search(r"[\u0900-\u097F]", w)][:n_each]
    en = [w for w, _ in pairs if not re.search(r"[\u0900-\u097F]", w)][:n_each]
    order = {w: i for i, (w, _) in enumerate(pairs)}
    return sorted(hi + en, key=order.get)


def speech_topics(passages: list[dict], topics: list[int]) -> dict[int, int]:
    """Each speech gets the topic holding most of its words (ignoring outliers, -1)."""
    weight: dict[int, collections.Counter] = collections.defaultdict(collections.Counter)
    for p, t in zip(passages, topics):
        weight[p["speech_id"]][t] += p["words"]
    out = {}
    for sid, c in weight.items():
        real = {t: w for t, w in c.items() if t != -1}
        out[sid] = max(real, key=real.get) if real else -1
    return out


def fit(dsn: str, reduce_outliers: bool = True, embedding_model=None, outlier_threshold: float = 0.15) -> dict:
    if embedding_model is None:
        # Passages are already embedded; the encoder is only needed to embed candidate
        # topic words for the MaximalMarginalRelevance step that removes near-duplicates.
        from sentence_transformers import SentenceTransformer

        embedding_model = SentenceTransformer(EMBED_MODEL)
    passages = [json.loads(l) for l in open(PASSAGES, encoding="utf-8")]
    vecs = np.load(EMBEDDINGS)
    assert len(passages) == len(vecs), "passages and embeddings are out of step; run `embed` again"
    docs = [p["text"] for p in passages]

    model = make_topic_model(len(docs), embedding_model=embedding_model)
    topics, _ = model.fit_transform(docs, vecs)
    outliers = sum(t == -1 for t in topics)
    log.info("%d topics; %d of %d passages (%.0f%%) were outliers", len(set(topics)) - (-1 in topics),
             outliers, len(topics), 100 * outliers / len(topics))
    if reduce_outliers and outliers:
        # Only move an outlier into a topic whose words it actually shares (c-TF-IDF
        # similarity). Embedding similarity is no use here: this encoder rates almost every
        # passage above 0.5 against some topic, so nearly all outliers would be forced in.
        topics = model.reduce_outliers(docs, topics, strategy="c-tf-idf", threshold=outlier_threshold)
        model.update_topics(docs, topics=topics, vectorizer_model=model.vectorizer_model)
        log.info("After reassigning close outliers: %d remain", sum(t == -1 for t in topics))

    info = model.get_topic_info()
    rows = []
    for _, r in info.iterrows():
        tid = int(r["Topic"])
        words = bilingual_words(model.get_topic(tid) or [])
        short = bilingual_words(model.get_topic(tid) or [], n_each=2)
        rows.append({"topic_id": tid, "size": int(r["Count"]), "words": words,
                     "label": "Outliers" if tid == -1 else " / ".join(short)})
    by_speech = speech_topics(passages, list(topics))

    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        conn.execute(SCHEMA.read_text())
        cur.execute("TRUNCATE topics, passages")
        cur.executemany(
            "INSERT INTO topics (topic_id, label, top_words, n_passages) VALUES (%s, %s, %s, %s)",
            [(r["topic_id"], r["label"], r["words"], r["size"]) for r in rows],
        )
        cur.executemany(
            "INSERT INTO passages (speech_id, idx, words, topic_id) VALUES (%s, %s, %s, %s)",
            [(p["speech_id"], p["idx"], p["words"], int(t)) for p, t in zip(passages, topics)],
        )
        cur.execute("UPDATE speeches SET topic_id = NULL")
        cur.executemany("UPDATE speeches SET topic_id = %s WHERE speech_id = %s",
                        [(t, sid) for sid, t in by_speech.items()])
        conn.commit()

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    with open(MODEL_DIR / "topics_overview.csv", "w", encoding="utf-8") as fh:
        fh.write("topic_id,passages,label,top_words\n")
        for r in rows:
            fh.write(f'{r["topic_id"]},{r["size"]},"{r["label"]}","{" ".join(r["words"])}"\n')
    try:  # interactive charts for the README / write-up; optional
        model.visualize_barchart(top_n_topics=16, n_words=8).write_html(MODEL_DIR / "topic_words.html")
        model.visualize_topics().write_html(MODEL_DIR / "topic_map.html")
    except Exception as e:  # plotly missing or too few topics to draw a map
        log.info("Skipped charts: %s", e)
    log.info("Wrote topics to Postgres and %s", MODEL_DIR / "topics_overview.csv")
    return {"topics": len(rows) - (1 if any(r["topic_id"] == -1 for r in rows) else 0),
            "passages": len(passages), "speeches": len(by_speech)}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("step", choices=["embed", "fit", "all"])
    ap.add_argument("--dsn", default=config.DATABASE_URL)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--outlier-threshold", type=float, default=0.15,
                    help="word (c-TF-IDF) similarity needed to move an outlier into a topic (higher = stricter)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.step in ("embed", "all"):
        embed(args.dsn, args.batch_size)
    if args.step in ("fit", "all"):
        print(fit(args.dsn, outlier_threshold=args.outlier_threshold))


if __name__ == "__main__":
    main()
