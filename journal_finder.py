"""Journal finder and topic clustering workflow.

This module reads computer science articles from the supplied SQLite database,
represents article text with TF-IDF, recommends journals for a new abstract,
and generates topic clusters from the same article vectors.
"""

from __future__ import annotations

import argparse
import html
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import MiniBatchKMeans
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import normalize


DB_PATH = Path("CompSciencePub.sqlite")
OUTPUT_DIR = Path("outputs")
RANDOM_STATE = 42
REQUIRED_TABLES = {
    "AcademicRecord",
    "AcademicRecordAbstract",
    "Publication",
    "AcademicRecordKeyword",
    "AcademicRecordKeywordPlus",
    "AcademicRecordSubject",
}


EXTRA_STOP_WORDS = {
    "article",
    "based",
    "data",
    "different",
    "method",
    "methods",
    "model",
    "models",
    "paper",
    "problem",
    "propose",
    "proposed",
    "result",
    "results",
    "show",
    "study",
    "system",
    "systems",
    "using",
}


@dataclass
class JournalFinder:
    """Centroid-based journal recommender over TF-IDF article vectors."""

    vectorizer: TfidfVectorizer
    journal_ids: np.ndarray
    journal_names: np.ndarray
    journal_vectors: sparse.csr_matrix
    journal_article_counts: np.ndarray

    def recommend(self, abstract: str, top_n: int = 5) -> pd.DataFrame:
        """Return the top journals ranked by cosine similarity."""
        query = self.vectorizer.transform([clean_text(abstract)])
        scores = cosine_similarity(query, self.journal_vectors).ravel()
        order = np.argsort(scores)[::-1][:top_n]
        return pd.DataFrame(
            {
                "rank": np.arange(1, len(order) + 1),
                "journal_id": self.journal_ids[order],
                "journal": self.journal_names[order],
                "similarity": scores[order],
                "training_articles": self.journal_article_counts[order],
            }
        )


def clean_text(value: object) -> str:
    """Normalize HTML-heavy text into plain lowercase text."""
    if value is None or pd.isna(value):
        return ""
    text = html.unescape(str(value))
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[^A-Za-z0-9+\-# ]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip().lower()


def connect_readonly(db_path: Path) -> sqlite3.Connection:
    """Open the SQLite database in read-only mode and validate required tables."""
    db_path = Path(db_path)
    if not db_path.exists():
        raise FileNotFoundError(
            f"Database file was not found: {db_path}. "
            "Pass the correct path with --db or place CompSciencePub.sqlite in the project root."
        )
    if db_path.stat().st_size == 0:
        raise ValueError(
            f"Database file is empty: {db_path}. "
            "This usually happens when SQLite creates a new empty file for a wrong path."
        )

    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    connection = sqlite3.connect(uri, uri=True)
    existing_tables = {
        row[0]
        for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
    }
    missing_tables = sorted(REQUIRED_TABLES - existing_tables)
    if missing_tables:
        connection.close()
        raise ValueError(
            f"Database file does not have the expected project tables: {db_path}. "
            f"Missing tables: {', '.join(missing_tables)}"
        )
    return connection


def load_articles(db_path: Path = DB_PATH, min_journal_articles: int = 5) -> pd.DataFrame:
    """Load article abstracts and metadata from the database."""
    query = """
    WITH keyword_text AS (
        SELECT ark.AcademicRecordId, group_concat(k.Name, ' ') AS keywords
        FROM AcademicRecordKeyword ark
        JOIN AcademicKeyword k ON k.AcademicKeywordID = ark.AcademicKeywordId
        GROUP BY ark.AcademicRecordId
    ),
    keyword_plus_text AS (
        SELECT ark.AcademicRecordId, group_concat(k.Name, ' ') AS keyword_plus
        FROM AcademicRecordKeywordPlus ark
        JOIN AcademicKeywordPlus k ON k.AcademicKeywordPlusID = ark.AcademicKeywordPlusId
        GROUP BY ark.AcademicRecordId
    ),
    subject_text AS (
        SELECT ars.AcademicRecordId, group_concat(s.NameEn, ' | ') AS subjects
        FROM AcademicRecordSubject ars
        JOIN AcademicSubject s ON s.AcademicSubjectID = ars.AcademicSubjectId
        GROUP BY ars.AcademicRecordId
    )
    SELECT
        ar.AcademicRecordID AS article_id,
        ar.Title AS title,
        ar.PubYear AS pub_year,
        p.PublicationID AS journal_id,
        p.Name AS journal,
        aa.AbstractText AS abstract,
        COALESCE(kt.keywords, '') AS keywords,
        COALESCE(kpt.keyword_plus, '') AS keyword_plus,
        COALESCE(st.subjects, '') AS subjects_raw
    FROM AcademicRecord ar
    JOIN AcademicRecordAbstract aa ON aa.AcademicRecordId = ar.AcademicRecordID
    JOIN Publication p ON p.PublicationID = ar.PublicationId
    LEFT JOIN keyword_text kt ON kt.AcademicRecordId = ar.AcademicRecordID
    LEFT JOIN keyword_plus_text kpt ON kpt.AcademicRecordId = ar.AcademicRecordID
    LEFT JOIN subject_text st ON st.AcademicRecordId = ar.AcademicRecordID
    WHERE trim(COALESCE(aa.AbstractText, '')) <> ''
    """
    with connect_readonly(db_path) as connection:
        articles = pd.read_sql_query(query, connection)

    articles["subjects"] = articles["subjects_raw"].map(clean_text)
    for column in ["title", "abstract", "keywords", "keyword_plus"]:
        articles[column] = articles[column].map(clean_text)

    articles["document"] = (
        articles["title"]
        + " "
        + articles["title"]
        + " "
        + articles["abstract"]
        + " "
        + articles["keywords"]
        + " "
        + articles["keyword_plus"]
        + " "
        + articles["subjects"]
        + " "
        + articles["subjects"]
    ).str.strip()

    counts = articles["journal_id"].value_counts()
    keep_ids = counts[counts >= min_journal_articles].index
    articles = articles[articles["journal_id"].isin(keep_ids)].copy()
    articles = articles[articles["document"].str.len() > 50].reset_index(drop=True)
    return articles


def make_vectorizer(max_features: int = 60000) -> TfidfVectorizer:
    """Build the shared TF-IDF vectorizer."""
    stop_words = sorted(ENGLISH_STOP_WORDS.union(EXTRA_STOP_WORDS))
    return TfidfVectorizer(
        max_features=max_features,
        min_df=3,
        max_df=0.85,
        ngram_range=(1, 2),
        sublinear_tf=True,
        stop_words=stop_words,
    )


def build_journal_finder(
    articles: pd.DataFrame,
    max_features: int = 60000,
) -> tuple[JournalFinder, sparse.csr_matrix]:
    """Fit TF-IDF and build normalized journal centroids."""
    vectorizer = make_vectorizer(max_features=max_features)
    article_vectors = vectorizer.fit_transform(articles["document"])
    finder = build_journal_finder_from_vectors(articles, vectorizer, article_vectors)
    return finder, article_vectors


def build_journal_finder_from_vectors(
    articles: pd.DataFrame,
    vectorizer: TfidfVectorizer,
    article_vectors: sparse.csr_matrix,
) -> JournalFinder:
    grouped = articles.groupby(["journal_id", "journal"], sort=True).indices
    journal_ids: list[int] = []
    journal_names: list[str] = []
    journal_article_counts: list[int] = []
    journal_vectors: list[sparse.csr_matrix] = []

    for (journal_id, journal_name), indices in grouped.items():
        centroid = article_vectors[list(indices)].mean(axis=0)
        journal_ids.append(int(journal_id))
        journal_names.append(str(journal_name))
        journal_article_counts.append(len(indices))
        journal_vectors.append(sparse.csr_matrix(centroid))

    matrix = normalize(sparse.vstack(journal_vectors), norm="l2", axis=1)
    return JournalFinder(
        vectorizer=vectorizer,
        journal_ids=np.array(journal_ids),
        journal_names=np.array(journal_names),
        journal_vectors=matrix,
        journal_article_counts=np.array(journal_article_counts),
    )


def evaluate_recommender(
    articles: pd.DataFrame,
    max_features: int = 60000,
    test_size: float = 0.2,
) -> pd.DataFrame:
    """Measure top-k recommendation accuracy with a stratified holdout split."""
    eligible = articles.groupby("journal_id").filter(lambda group: len(group) >= 2)
    train, test = train_test_split(
        eligible,
        test_size=test_size,
        random_state=RANDOM_STATE,
        stratify=eligible["journal_id"],
    )
    vectorizer = make_vectorizer(max_features=max_features)
    train_vectors = vectorizer.fit_transform(train["document"])
    finder = build_journal_finder_from_vectors(train.reset_index(drop=True), vectorizer, train_vectors)
    query_vectors = vectorizer.transform(test["document"])
    scores = cosine_similarity(query_vectors, finder.journal_vectors)
    journal_id_by_col = finder.journal_ids

    rows = []
    for k in [1, 3, 5, 10]:
        top_k = np.argsort(scores, axis=1)[:, -k:]
        hits = [
            int(true_id in journal_id_by_col[top_k[row_index]])
            for row_index, true_id in enumerate(test["journal_id"].to_numpy())
        ]
        rows.append({"metric": f"top_{k}_accuracy", "value": float(np.mean(hits))})
    rows.extend(
        [
            {"metric": "train_articles", "value": int(len(train))},
            {"metric": "test_articles", "value": int(len(test))},
            {"metric": "evaluated_journals", "value": int(test["journal_id"].nunique())},
        ]
    )
    return pd.DataFrame(rows)


def top_terms_for_clusters(
    model: MiniBatchKMeans,
    vectorizer: TfidfVectorizer,
    terms_per_cluster: int = 12,
) -> dict[int, list[str]]:
    terms = np.array(vectorizer.get_feature_names_out())
    top_terms = {}
    for cluster_id, center in enumerate(model.cluster_centers_):
        order = np.argsort(center)[::-1][:terms_per_cluster]
        top_terms[cluster_id] = terms[order].tolist()
    return top_terms


def cluster_topics(
    articles: pd.DataFrame,
    article_vectors: sparse.csr_matrix,
    vectorizer: TfidfVectorizer,
    n_clusters: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cluster article vectors and summarize each topic cluster."""
    model = MiniBatchKMeans(
        n_clusters=n_clusters,
        random_state=RANDOM_STATE,
        batch_size=1024,
        n_init="auto",
    )
    labels = model.fit_predict(article_vectors)
    clustered = articles.copy()
    clustered["cluster"] = labels
    terms = top_terms_for_clusters(model, vectorizer)

    summaries = []
    for cluster_id in sorted(clustered["cluster"].unique()):
        part = clustered[clustered["cluster"] == cluster_id]
        subject_counts = (
            part["subjects_raw"]
            .str.split("|")
            .explode()
            .map(lambda value: str(value).strip())
            .replace("", np.nan)
            .dropna()
            .value_counts()
            .head(5)
        )
        journal_counts = part["journal"].value_counts().head(5)
        summaries.append(
            {
                "cluster": int(cluster_id),
                "article_count": int(len(part)),
                "top_terms": ", ".join(terms[int(cluster_id)]),
                "top_subjects": "; ".join(f"{name} ({count})" for name, count in subject_counts.items()),
                "top_journals": "; ".join(f"{name} ({count})" for name, count in journal_counts.items()),
            }
        )

    cluster_summary = pd.DataFrame(summaries).sort_values("cluster").reset_index(drop=True)
    cluster_assignments = clustered[
        ["article_id", "title", "journal", "pub_year", "cluster", "subjects_raw"]
    ].copy()
    cluster_assignments = cluster_assignments.rename(columns={"subjects_raw": "subjects"})
    return cluster_summary, cluster_assignments


def save_project_outputs(
    db_path: Path = DB_PATH,
    output_dir: Path = OUTPUT_DIR,
    n_clusters: int = 10,
    min_journal_articles: int = 5,
    max_features: int = 60000,
) -> dict[str, Path]:
    """Run the full analysis workflow and write reproducible CSV outputs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    articles = load_articles(db_path=db_path, min_journal_articles=min_journal_articles)
    finder, article_vectors = build_journal_finder(articles, max_features=max_features)
    evaluation = evaluate_recommender(articles, max_features=max_features)
    cluster_summary, cluster_assignments = cluster_topics(
        articles, article_vectors, finder.vectorizer, n_clusters=n_clusters
    )

    data_summary = pd.DataFrame(
        [
            {"metric": "articles_used", "value": int(len(articles))},
            {"metric": "journals_used", "value": int(articles["journal_id"].nunique())},
            {"metric": "year_min", "value": int(articles["pub_year"].min())},
            {"metric": "year_max", "value": int(articles["pub_year"].max())},
            {"metric": "clusters", "value": int(n_clusters)},
            {"metric": "min_journal_articles", "value": int(min_journal_articles)},
            {"metric": "tfidf_max_features", "value": int(max_features)},
        ]
    )

    paths = {
        "data_summary": output_dir / "data_summary.csv",
        "evaluation": output_dir / "journal_recommendation_evaluation.csv",
        "clusters": output_dir / "topic_clusters.csv",
        "cluster_assignments": output_dir / "cluster_assignments.csv",
    }
    data_summary.to_csv(paths["data_summary"], index=False)
    evaluation.to_csv(paths["evaluation"], index=False)
    cluster_summary.to_csv(paths["clusters"], index=False)
    cluster_assignments.to_csv(paths["cluster_assignments"], index=False)
    return paths


def read_abstract_from_args(args: argparse.Namespace) -> str:
    if args.abstract:
        return args.abstract
    if args.abstract_file:
        return Path(args.abstract_file).read_text(encoding="utf-8")
    raise SystemExit("Provide --abstract or --abstract-file for recommendation mode.")


def print_table(rows: pd.DataFrame) -> None:
    with pd.option_context("display.max_colwidth", 90, "display.width", 140):
        print(rows.to_string(index=False))


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Recommend computer science journals from an article abstract.")
    parser.add_argument("--db", default=str(DB_PATH), help="Path to the CompSciencePub.sqlite database.")
    parser.add_argument("--min-journal-articles", type=int, default=5, help="Minimum article count required for a journal.")
    parser.add_argument("--max-features", type=int, default=60000, help="Maximum TF-IDF vocabulary size.")

    subparsers = parser.add_subparsers(dest="command", required=True)

    recommend = subparsers.add_parser("recommend", help="List the most suitable journals.")
    recommend.add_argument("--abstract", help="Article abstract text.")
    recommend.add_argument("--abstract-file", help="UTF-8 text file containing the article abstract.")
    recommend.add_argument("--top-n", type=int, default=5, help="Number of journals to return.")

    evaluate = subparsers.add_parser("evaluate", help="Run holdout evaluation.")
    evaluate.add_argument("--output-dir", default=str(OUTPUT_DIR), help="Directory for CSV outputs.")

    cluster = subparsers.add_parser("cluster", help="Generate topic clusters and CSV outputs.")
    cluster.add_argument("--output-dir", default=str(OUTPUT_DIR), help="Directory for CSV outputs.")
    cluster.add_argument("--clusters", type=int, default=10, help="Number of topic clusters.")

    full = subparsers.add_parser("run-all", help="Create all project CSV output files.")
    full.add_argument("--output-dir", default=str(OUTPUT_DIR), help="Directory for CSV outputs.")
    full.add_argument("--clusters", type=int, default=10, help="Number of topic clusters.")
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> None:
    args = parse_args(argv)
    db_path = Path(args.db)

    if args.command == "run-all":
        paths = save_project_outputs(
            db_path=db_path,
            output_dir=Path(args.output_dir),
            n_clusters=args.clusters,
            min_journal_articles=args.min_journal_articles,
            max_features=args.max_features,
        )
        for name, path in paths.items():
            print(f"{name}: {path}")
        return

    articles = load_articles(db_path=db_path, min_journal_articles=args.min_journal_articles)

    if args.command == "recommend":
        finder, _ = build_journal_finder(articles, max_features=args.max_features)
        recommendations = finder.recommend(read_abstract_from_args(args), top_n=args.top_n)
        print_table(recommendations)
    elif args.command == "evaluate":
        evaluation = evaluate_recommender(articles, max_features=args.max_features)
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        path = output_dir / "journal_recommendation_evaluation.csv"
        evaluation.to_csv(path, index=False)
        print_table(evaluation)
        print(f"saved: {path}")
    elif args.command == "cluster":
        finder, article_vectors = build_journal_finder(articles, max_features=args.max_features)
        cluster_summary, cluster_assignments = cluster_topics(
            articles, article_vectors, finder.vectorizer, n_clusters=args.clusters
        )
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        summary_path = output_dir / "topic_clusters.csv"
        assignments_path = output_dir / "cluster_assignments.csv"
        cluster_summary.to_csv(summary_path, index=False)
        cluster_assignments.to_csv(assignments_path, index=False)
        print_table(cluster_summary)
        print(f"saved: {summary_path}")
        print(f"saved: {assignments_path}")


if __name__ == "__main__":
    main()
