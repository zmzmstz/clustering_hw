# Computer Science Journal Finder

I built this project to recommend suitable computer science journals from an article abstract and to group articles into topic clusters. I used TF-IDF to represent article texts, cosine similarity to compare abstracts with journal profiles, and MiniBatchKMeans to generate topic clusters.

There are two ways to run the project:

1. Run the model from the terminal with `journal_finder.py`.
2. Run the visual interface with Streamlit using `streamlit_app.py`.

## Installation

First, install the required Python packages:

```powershell
pip install -r requirements.txt
```

The project needs the SQLite database file:

```text
CompSciencePub.sqlite
```

The code expects this database file to be available locally. If the database is in the project root, the commands can be shorter. If it is in another folder, pass its path with `--db`.

## Running `journal_finder.py` from Terminal

`journal_finder.py` is the main model file. It can load the database, prepare the text data, build the TF-IDF model, recommend journals, evaluate the recommendation quality, and generate topic clusters.

### 1. Recommend Journals for an Abstract

Use this command to enter an abstract directly in the terminal:

```powershell
python journal_finder.py --db CompSciencePub.sqlite recommend --abstract "This paper presents a neural network approach for image classification using convolutional architectures." --top-n 5
```

This prints a table with:

- `rank`
- `journal_id`
- `journal`
- `similarity`
- `training_articles`

If the database is not in the project root, give the full or relative path:

```powershell
python journal_finder.py --db path\to\CompSciencePub.sqlite recommend --abstract "Your abstract text here" --top-n 5
```

### 2. Recommend Journals from a Text File

If the abstract is long, save it in a `.txt` file and run:

```powershell
python journal_finder.py --db CompSciencePub.sqlite recommend --abstract-file abstract.txt --top-n 5
```

### 3. Run Model Evaluation

This command runs a holdout evaluation and calculates top-k accuracy:

```powershell
python journal_finder.py --db CompSciencePub.sqlite evaluate --output-dir pre_analysis
```

It creates:

```text
pre_analysis/journal_recommendation_evaluation.csv
```

### 4. Generate Topic Clusters

This command creates topic clusters from the article vectors:

```powershell
python journal_finder.py --db CompSciencePub.sqlite cluster --output-dir pre_analysis --clusters 10
```

It creates:

```text
pre_analysis/topic_clusters.csv
pre_analysis/cluster_assignments.csv
```

### 5. Run Everything

To generate all outputs at once:

```powershell
python journal_finder.py --db CompSciencePub.sqlite run-all --output-dir pre_analysis --clusters 10
```

This creates:

```text
pre_analysis/data_summary.csv
pre_analysis/journal_recommendation_evaluation.csv
pre_analysis/topic_clusters.csv
pre_analysis/cluster_assignments.csv
```

## Running the Streamlit UI

The Streamlit app gives a simple visual interface for the same model.

Start it with:

```powershell
python -m streamlit run streamlit_app.py
```

After running the command, Streamlit opens a local web page in the browser. If it does not open automatically, use the local URL shown in the terminal, usually:

```text
http://localhost:8501
```

## Streamlit Sections

### Recommend Journals

In this section, I enter an article abstract into the text box and click:

```text
Find suitable journals
```

The app builds the model and returns the top journal recommendations as a table.

### Pre-analysis

This section reads the CSV files from:

```text
pre_analysis/
```

It shows:

- dataset summary cards
- top-k evaluation chart
- topic cluster chart
- cluster details

If the CSV files are missing or outdated, click:

```text
Generate / update CSV outputs
```

### Live Analysis

This section runs evaluation and clustering directly inside the interface. It is useful when I want to test the model without typing terminal commands.

Available buttons:

- `Run evaluation`
- `Run topic clustering`

## Main Files

- `journal_finder.py`: terminal-based model workflow
- `streamlit_app.py`: visual Streamlit interface
- `pre_analysis/`: generated CSV summaries used by the UI
- `requirements.txt`: required Python packages
