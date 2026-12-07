# DS_6021_Project_NBA
Using predictive and classification modeling techniques to predict NBA player scoring and positions

## Dashboard (Streamlit)

`dashboard/app.py` rebuilds every model straight from the repo data (same features, seeds and splits as
`clustering.ipynb`, `lineups.ipynb`, `Impactful_Win_Stats.ipynb` and `NBA Lin Reg/final_project_predictive_modeling.ipynb`),
so it stays in sync when the data or notebooks change.

Pages: Overview · Data & Exploration · Models & Performance · Team Explorer · Player Explorer · Win Probability Lab · Conclusions

**AI-assisted code:** `dashboard/` was partially written with Claude (Anthropic) in Claude Code. It was tested by
checking that every rebuilt model reproduces the notebook outputs exactly.

```bash
pip install -r dashboard/requirements.txt
streamlit run dashboard/app.py
```

To host it: on share.streamlit.io, create an app from this repo with main file `dashboard/app.py`.

---
