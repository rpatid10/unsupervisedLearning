# Research Paper Recommendation Using Semantic Clustering

## Files
- `Research_Paper_Recommendation_Semantic_Clustering.ipynb` — complete step-by-step notebook.
- `app.py` — Streamlit website.
- `data/starter_papers.csv` — small illustrative starter dataset for smoke testing only.
- `report.pdf` — project report draft.
- `presentation.pptx` — presentation deck.
- `requirements.txt` — Python dependencies.

## Dataset (Kaggle)
Use **ArXiv Paper Abstracts**: https://www.kaggle.com/datasets/spsayakpaul/arxiv-paper-abstracts

Download and extract the CSV to `data/arxiv_data.csv`. In the notebook set `USE_KAGGLE_DATA = True` and verify `KAGGLE_CSV_PATH`. The dataset is not bundled because Kaggle downloads may require sign-in and its license/redistribution terms should be respected. The starter CSV is synthetic illustrative content, not the Kaggle corpus.

## Run in Jupyter
```bash
python -m pip install -r requirements-notebook.txt
jupyter notebook
```
Open the notebook and run all cells. First run of Sentence-BERT downloads `all-MiniLM-L6-v2`; if unavailable, the notebook falls back to TF-IDF.

## Run website
```bash
python -m pip install -r requirements.txt
streamlit run app.py
```
Put the Kaggle CSV in `data/`. The app loads the first non-starter CSV it finds. The app attempts Sentence-BERT and falls back to TF-IDF if unavailable.

## Important academic note
Run the notebook on the Kaggle dataset before submission. Record actual metrics and screenshots from your own execution. Do not present starter-data outputs or placeholder metrics as Kaggle experimental results.
