from pathlib import Path

import pandas as pd
import streamlit as st

from journal_finder import (
    DB_PATH,
    save_project_outputs,
    build_journal_finder,
    cluster_topics,
    evaluate_recommender,
    load_articles,
)


st.set_page_config(page_title="Computer Science Journal Finder", layout="wide")

SUMMARY_OUTPUT_DIR = Path("pre_analysis")


def find_default_database() -> Path:
    candidates = [
        DB_PATH,
        Path("gitignore") / DB_PATH,
        Path("gitignore") / "docs" / DB_PATH,
        Path("..") / DB_PATH,
        Path("..") / "gitignore" / DB_PATH,
        Path("..") / "gitignore" / "docs" / DB_PATH,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return DB_PATH


@st.cache_data(show_spinner=False)
def get_articles(db_path: str, min_journal_articles: int) -> pd.DataFrame:
    return load_articles(Path(db_path), min_journal_articles=min_journal_articles)


@st.cache_resource(show_spinner=False)
def get_model(db_path: str, min_journal_articles: int, max_features: int):
    articles = get_articles(db_path, min_journal_articles)
    finder, article_vectors = build_journal_finder(articles, max_features=max_features)
    return articles, finder, article_vectors


def read_summary_output(file_name: str) -> pd.DataFrame | None:
    path = SUMMARY_OUTPUT_DIR / file_name
    if path.exists():
        return pd.read_csv(path)
    return None


def show_summary_visual(file_name: str, data: pd.DataFrame) -> None:
    if file_name == "data_summary.csv":
        values = dict(zip(data["metric"], data["value"]))
        cols = st.columns(4)
        cols[0].metric("Articles", f"{int(values.get('articles_used', 0)):,}")
        cols[1].metric("Journals", f"{int(values.get('journals_used', 0)):,}")
        cols[2].metric("Year Range", f"{int(values.get('year_min', 0))}-{int(values.get('year_max', 0))}")
        cols[3].metric("Clusters", f"{int(values.get('clusters', 0))}")
        return

    if file_name == "journal_recommendation_evaluation.csv":
        chart_data = data[data["metric"].str.contains("accuracy")].copy()
        chart_data["metric"] = chart_data["metric"].str.replace("_accuracy", "", regex=False).str.upper()
        st.bar_chart(chart_data, x="metric", y="value", height=360)
        return

    if file_name == "topic_clusters.csv":
        chart_data = data[["cluster", "article_count"]].copy()
        chart_data["cluster"] = chart_data["cluster"].astype(str)
        st.bar_chart(chart_data, x="cluster", y="article_count", height=360)

        selected_cluster = st.selectbox("Show cluster details", data["cluster"].tolist())
        detail = data[data["cluster"] == selected_cluster].iloc[0]
        st.markdown(f"**Top terms:** {detail['top_terms']}")
        st.markdown(f"**Top subjects:** {detail['top_subjects']}")
        st.markdown(f"**Top journals:** {detail['top_journals']}")


st.title("Computer Science Journal Finder")
st.caption("Enter an abstract, view journal recommendations, and test the model directly from this interface.")

with st.sidebar:
    st.header("Settings")
    db_path = str(find_default_database())
    min_journal_articles = st.number_input("Minimum articles per journal", min_value=1, max_value=50, value=5)
    max_features = st.number_input("TF-IDF max features", min_value=1000, max_value=100000, value=60000, step=1000)
    top_n = st.slider("Number of journals to recommend", min_value=1, max_value=10, value=5)

if not Path(db_path).exists():
    st.error(
        "I could not find `CompSciencePub.sqlite`. "
        "The database is not included in GitHub because it is large. "
        "Place it in the project root or under `gitignore/docs/CompSciencePub.sqlite`."
    )
    st.stop()

tab_recommend, tab_outputs, tab_live = st.tabs(["Recommend Journals", "Pre-analysis", "Live Analysis"])

with tab_recommend:
    sample = (
        "This paper presents a neural network approach for image classification using deep learning, "
        "convolutional architectures, and feature extraction from large visual datasets."
    )
    abstract = st.text_area("Article abstract", value=sample, height=180)
    if st.button("Find suitable journals", type="primary"):
        with st.spinner("Building the model and ranking journals..."):
            _, finder, _ = get_model(db_path, int(min_journal_articles), int(max_features))
            recommendations = finder.recommend(abstract, top_n=int(top_n))
        st.dataframe(recommendations, width="stretch")

with tab_outputs:
    st.subheader("Pre-generated CSV outputs")
    st.write("This section shows the summary results stored in the `pre_analysis/` folder.")

    if st.button("Generate / update CSV outputs"):
        with st.spinner("Preparing summary CSV outputs..."):
            save_project_outputs(
                db_path=Path(db_path),
                output_dir=SUMMARY_OUTPUT_DIR,
                n_clusters=10,
                min_journal_articles=int(min_journal_articles),
                max_features=int(max_features),
            )
        st.success("CSV outputs are ready.")

    output_choice = st.selectbox(
        "Select output",
        [
            "data_summary.csv",
            "journal_recommendation_evaluation.csv",
            "topic_clusters.csv",
        ],
    )
    output_data = read_summary_output(output_choice)
    if output_data is None:
        st.info("This output has not been generated yet. Use the button above to create the CSV files.")
    else:
        show_summary_visual(output_choice, output_data)
        st.dataframe(output_data, width="stretch")

with tab_live:
    st.subheader("Run the model from the interface")
    st.write("This section runs evaluation and clustering without using the terminal.")
    clusters = st.slider("Number of clusters", min_value=2, max_value=20, value=10)
    col_eval, col_cluster = st.columns(2)

    with col_eval:
        if st.button("Run evaluation"):
            with st.spinner("Running holdout evaluation..."):
                articles = get_articles(db_path, int(min_journal_articles))
                evaluation = evaluate_recommender(articles, max_features=int(max_features))
            st.dataframe(evaluation, width="stretch")

    with col_cluster:
        if st.button("Run topic clustering"):
            with st.spinner("Generating topic clusters..."):
                articles, finder, article_vectors = get_model(db_path, int(min_journal_articles), int(max_features))
                cluster_summary, _ = cluster_topics(articles, article_vectors, finder.vectorizer, n_clusters=int(clusters))
            st.dataframe(cluster_summary, width="stretch")
