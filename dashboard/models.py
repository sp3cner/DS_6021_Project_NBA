"""AI-ASSISTED CODE: written partially with Claude (Anthropic) in Claude Code

Rebuilds every model from the project notebooks so the dashboard always matches the repo data.

- Win totals (linear regression)  -> NBA Lin Reg/final_project_predictive_modeling.ipynb  (Jackson)
- Win probability (ridge/logistic) -> Impactful_Win_Stats.ipynb                          (Matthew)
- Player archetypes (KMeans)       -> clustering.ipynb                                   (Aidan)
- Starting-lineup archetypes       -> lineups.ipynb                                      (Aidan)

Settings (features, seeds, splits, K) are copied from those notebooks unchanged.
"""
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.cluster import KMeans
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import (mean_absolute_error, r2_score, root_mean_squared_error,
                             silhouette_samples, silhouette_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
PLAYERS_DIR = ROOT / "Project Data -- Players"
TEAMS_DIR = ROOT / "Project Data -- Teams"
LINREG_CSV = ROOT / "NBA Lin Reg" / "season_21_25_as.csv"

# ----------------------------------------------------------------------------------------------
# Player archetypes (clustering.ipynb section 7.1, lineups.ipynb section 1)
# ----------------------------------------------------------------------------------------------
FEATURES_FULL = ["pct_fga_3_pt", "pct_pts_paint", "pct_pts_2_pt_mr", "fta_rate", "pct_uast_fgm",
                 "ast_pct", "usg_pct", "oreb_pct", "dreb_pct", "pct_blk", "pct_stl", "pct_pts_fb"]
FEATURE_LABELS = {
    "pct_fga_3_pt": "3PT share of shots", "pct_pts_paint": "Paint share of points",
    "pct_pts_2_pt_mr": "Mid-range share of points", "fta_rate": "FT rate",
    "pct_uast_fgm": "Unassisted makes", "ast_pct": "Assist %", "usg_pct": "Usage %",
    "oreb_pct": "OREB %", "dreb_pct": "DREB %", "pct_blk": "Share of team blocks",
    "pct_stl": "Share of team steals", "pct_pts_fb": "Fast-break share of points",
}
MIN_MINUTES = 500
K_FULL = 6
ARCHETYPE_NAMES = {
    0: "Three-level shot-maker",
    1: "Rim-running big",
    2: "Slashing / transition wing",
    3: "Spot-up shooter",
    4: "On-ball creator",
    5: "Skilled / stretch big",
}
ARCHETYPES = ["On-ball creator", "Three-level shot-maker", "Spot-up shooter",
              "Slashing / transition wing", "Skilled / stretch big", "Rim-running big"]
ARCHETYPE_BLURBS = {
    "On-ball creator": "Highest usage, assist % and unassisted makes; the primary engine of an offense.",
    "Three-level shot-maker": "Most mid-range scoring of any group; mostly self-created shots plus secondary playmaking.",
    "Spot-up shooter": "Most shots are threes and few makes are unassisted; spaces the floor for creators.",
    "Slashing / transition wing": "Paint scoring plus threes; leads all groups in steals and fast-break points.",
    "Skilled / stretch big": "Rebounds and blocks like a big but takes threes and mid-range shots with higher usage.",
    "Rim-running big": "Nearly all points in the paint, almost no threes, highest offensive rebounding and blocks.",
}
EXPECTED_SIZES = {"Spot-up shooter": 765, "Three-level shot-maker": 719, "Slashing / transition wing": 682,
                  "On-ball creator": 558, "Skilled / stretch big": 452, "Rim-running big": 449}


def _kmeans(k):
    return KMeans(n_clusters=k, init="k-means++", n_init=20, random_state=6021,
                  algorithm="lloyd", tol=0, max_iter=300)


def load_player_table():
    keys = ["player_id", "season", "season_type"]
    base = pd.read_csv(PLAYERS_DIR / "base_stats_NBA_players.csv")
    adv = pd.read_csv(PLAYERS_DIR / "adv_stats_NBA_players.csv").rename(columns={"min": "min_pg"})
    scoring = pd.read_csv(PLAYERS_DIR / "scoring_stats_NBA_players.csv")
    usage = pd.read_csv(PLAYERS_DIR / "usage_stats_NBA_players.csv")
    df = base.copy()
    for other in [adv, scoring, usage]:
        df = df.merge(other[keys + [c for c in other.columns if c not in df.columns]],
                      on=keys, how="inner", validate="1:1")
    reg = df[df["season_type"] == "Regular Season"].copy()
    reg["ppg"] = reg["pts"] / reg["gp"]
    reg["rpg"] = reg["reb"] / reg["gp"]
    reg["apg"] = reg["ast"] / reg["gp"]
    reg["fta_rate"] = reg["fta"] / reg["fga"].replace(0, np.nan)
    return reg.reset_index(drop=True)


def fit_archetypes():
    """Returns (all regular-season player-seasons with archetype, centers table, z-center table, fit info)."""
    reg = load_player_table()
    players = reg[reg["min"] >= MIN_MINUTES].reset_index(drop=True)
    X = players[FEATURES_FULL].dropna()
    scaler = StandardScaler()
    Z = scaler.fit_transform(X)
    model = _kmeans(K_FULL)
    labels = model.fit_predict(Z)

    sizes = pd.Series(labels).map(ARCHETYPE_NAMES).value_counts().to_dict()
    names_ok = sizes == EXPECTED_SIZES

    # silhouette per qualifying player-season: how cleanly each one fits its archetype
    sil = pd.Series(silhouette_samples(Z, labels), index=X.index)
    players.loc[X.index, "silhouette"] = sil

    reg = reg.dropna(subset=FEATURES_FULL).copy()
    reg["archetype"] = pd.Series(model.predict(scaler.transform(reg[FEATURES_FULL])),
                                 index=reg.index).map(ARCHETYPE_NAMES)
    reg["low_minutes"] = reg["min"] < MIN_MINUTES
    reg = reg.merge(players[["player_id", "season", "silhouette"]], on=["player_id", "season"], how="left")
    reg["label"] = reg["player_name"] + " (" + reg["season"].astype(str) + ")"

    centers_z = pd.DataFrame(model.cluster_centers_, columns=FEATURES_FULL)
    centers_z.index = centers_z.index.map(ARCHETYPE_NAMES)
    centers_z = centers_z.loc[ARCHETYPES]

    qual = reg[~reg["low_minutes"]]
    profile = qual.groupby("archetype")[FEATURES_FULL + ["ppg", "min_pg", "ts_pct", "age"]].mean()
    profile.insert(0, "player_seasons", qual["archetype"].value_counts())
    profile = profile.loc[ARCHETYPES]

    info = {"n_player_seasons": len(X), "silhouette": silhouette_score(Z, labels),
            "inertia": model.inertia_, "names_ok": names_ok, "sizes": sizes,
            "scaler_mean": scaler.mean_, "scaler_scale": scaler.scale_}
    return reg, profile, centers_z, info


def cluster_diagnostics(k_max=10):
    reg = load_player_table()
    players = reg[reg["min"] >= MIN_MINUTES]
    Z = StandardScaler().fit_transform(players[FEATURES_FULL].dropna())
    rows = []
    for k in range(1, k_max + 1):
        m = _kmeans(k)
        lab = m.fit_predict(Z)
        rows.append({"K": k, "Inertia": m.inertia_,
                     "Silhouette": silhouette_score(Z, lab) if k > 1 else np.nan})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------
# Team stats, ridge + logistic win models (Impactful_Win_Stats.ipynb)
# ----------------------------------------------------------------------------------------------
FOUR_FACTORS = ["efg_pct", "tm_tov_pct", "oreb_pct", "fta_rate",
                "opp_efg_pct", "opp_tov_pct", "opp_oreb_pct", "opp_fta_rate"]
BROADER = FOUR_FACTORS + ["pace", "fg3_rate", "opp_fg3_rate", "ft_pct", "ast_pct", "stl_pg", "blk_pg",
                          "pf_pg", "pct_pts_paint", "pct_pts_fb", "pct_pts_off_tov", "pct_uast_fgm"]
FACTOR_LABELS = {
    "efg_pct": "Own eFG%", "tm_tov_pct": "Own turnover rate", "oreb_pct": "Own OREB%",
    "fta_rate": "Own FT rate", "opp_efg_pct": "Opponent eFG%", "opp_tov_pct": "Opponent turnover rate",
    "opp_oreb_pct": "Opponent OREB%", "opp_fta_rate": "Opponent FT rate",
}


def load_team_table():
    keys = ["team_id", "season", "season_type"]
    files = {k: pd.read_csv(TEAMS_DIR / f"{k}_stats_NBA_teams.csv")
             for k in ["base", "opponent", "adv", "fourfactors", "scoring"]}

    def strip(d, extra=()):
        drop = [c for c in d.columns if c.endswith("_rank")] + [
            "w", "l", "w_pct", "gp", "min", "league_id", "per_mode", "team_name", "plus_minus"] + list(extra)
        return d.drop(columns=[c for c in drop if c in d.columns and c not in keys])

    base, opp = files["base"], files["opponent"]
    gp = base["gp"]
    b = pd.DataFrame({k: base[k] for k in keys})
    for c in ["fgm", "fga", "fg3_m", "fg3_a", "ftm", "fta", "oreb", "dreb", "ast", "tov", "stl", "blk", "pf", "pts"]:
        b[c + "_pg"] = base[c] / gp
    b["fg3_rate"] = base.fg3_a / base.fga
    b["fg_pct"], b["fg3_pct"], b["ft_pct"] = base.fg_pct, base.fg3_pct, base.ft_pct

    o = pd.DataFrame({k: opp[k] for k in keys})
    o["opp_fg_pct"], o["opp_fg3_pct"] = opp.opp_fg_pct, opp.opp_fg3_pct
    o["opp_fg3_rate"] = opp.opp_fg3_a / opp.opp_fga
    o["opp_stl_pg"], o["opp_blk_pg"], o["opp_ast_pg"] = opp.opp_stl / gp, opp.opp_blk / gp, opp.opp_ast / gp

    adv_full = files["adv"]
    adv = strip(adv_full, ["e_off_rating", "off_rating", "e_def_rating", "def_rating", "e_net_rating",
                           "net_rating", "e_pace", "poss", "pace_per40", "pie"])
    ff = strip(files["fourfactors"], ["efg_pct", "tm_tov_pct", "oreb_pct"])
    sc = strip(files["scoring"])

    df = base[keys + ["team_name", "gp", "w", "l", "w_pct", "plus_minus"]].copy()
    for part in [b, o, adv, ff, sc]:
        df = df.merge(part, on=keys, validate="1:1")
    df = df.merge(adv_full[keys + ["off_rating", "def_rating", "net_rating"]], on=keys, validate="1:1")
    df["pt_diff_pg"] = df.plus_minus / df.gp
    return df[df.season_type == "Regular Season"].reset_index(drop=True)


def _make_models():
    return {"Ridge": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 30))),
            "Random Forest": RandomForestRegressor(200, min_samples_leaf=3, random_state=0, n_jobs=-1),
            "Gradient Boosting": GradientBoostingRegressor(n_estimators=200, max_depth=2, learning_rate=0.05,
                                                           subsample=0.8, random_state=0)}


def win_model_comparison(df):
    """Train <= 2024, test 2025-2026, plus leave-one-season-out CV, for 3 models x 2 feature sets."""
    y = df.w_pct
    tr, te = df.season <= 2024, df.season >= 2025
    baseline = 82 * mean_absolute_error(y[te], np.full(te.sum(), y[tr].mean()))
    rows = []
    for fname, F in [("Four factors (8)", FOUR_FACTORS), ("Broader (20)", BROADER)]:
        for mname in _make_models():
            p = _make_models()[mname].fit(df.loc[tr, F], y[tr]).predict(df.loc[te, F])
            pr = np.zeros(len(df))
            for s in df.season.unique():
                k = df.season != s
                pr[~k] = _make_models()[mname].fit(df.loc[k, F], y[k]).predict(df.loc[~k, F])
            rows.append({"Features": fname, "Model": mname,
                         "Test R²": r2_score(y[te], p), "Test MAE (wins)": 82 * mean_absolute_error(y[te], p),
                         "LOSO R²": r2_score(y, pr), "LOSO MAE (wins)": 82 * mean_absolute_error(y, pr)})
    return pd.DataFrame(rows), baseline


def four_factor_importance(df):
    F, y = FOUR_FACTORS, df.w_pct
    rg = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 30))).fit(df[F], y)
    tr, te = df.season <= 2024, df.season >= 2025
    rf = RandomForestRegressor(200, min_samples_leaf=3, random_state=0, n_jobs=-1).fit(df.loc[tr, F], y[tr])
    pi = permutation_importance(rf, df.loc[te, F], y[te], n_repeats=30, random_state=0)
    out = pd.DataFrame({"wins_per_SD": rg[-1].coef_ * 82, "perm_importance": pi.importances_mean,
                        "corr_w_pct": df[F].corrwith(y).values}, index=F)
    out["label"] = out.index.map(FACTOR_LABELS)
    return out.sort_values("wins_per_SD", key=abs, ascending=False)


def ridge_loso_predictions(df):
    """Out-of-sample predicted win % for every team-season (model never saw that season)."""
    F, y = FOUR_FACTORS, df.w_pct
    pr = pd.Series(np.nan, index=df.index)
    for s in df.season.unique():
        k = df.season != s
        m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 30))).fit(df.loc[k, F], y[k])
        pr[~k] = m.predict(df.loc[~k, F])
    return pr


class WinProbModel:
    """Game-level logistic regression on the four factors: each team-season counts w wins and l losses."""

    def __init__(self, df):
        X = pd.concat([df[FOUR_FACTORS], df[FOUR_FACTORS]]).values
        yy = np.r_[np.ones(len(df)), np.zeros(len(df))]
        wt = np.r_[df.w, df.l]
        self.mu, self.sd = X.mean(0), X.std(0)
        self.model = LogisticRegression(C=1e4, max_iter=2000).fit((X - self.mu) / self.sd, yy, sample_weight=wt)
        self.league_avg = pd.Series(self.mu, index=FOUR_FACTORS)

    def prob(self, **stats):
        x = self.league_avg.copy()
        for k, v in stats.items():
            x[k] = v
        return self.model.predict_proba(((x.values - self.mu) / self.sd).reshape(1, -1))[0, 1]

    def prob_rows(self, frame):
        return self.model.predict_proba((frame[FOUR_FACTORS].values - self.mu) / self.sd)[:, 1]


# ----------------------------------------------------------------------------------------------
# Win totals linear regression (final_project_predictive_modeling.ipynb)
# ----------------------------------------------------------------------------------------------
LINREG_FEATURES = ["sos", "pace", "net_rating", "age"]


def fit_win_totals():
    d = pd.read_csv(LINREG_CSV)
    X, y = d[LINREG_FEATURES], d["wins"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    ols = sm.OLS(y_train, sm.add_constant(X_train)).fit()
    d["predicted_wins"] = ols.predict(sm.add_constant(X))
    d["split"] = np.where(d.index.isin(X_test.index), "Test", "Train")
    d["residual"] = d["wins"] - d["predicted_wins"]
    d["season_end"] = d["season"].str[:4].astype(int) + 1
    d["team_name"] = d["team_name"].replace({"Los Angeles Clippers": "LA Clippers"})

    def metrics(yt, yp):
        return {"R²": r2_score(yt, yp), "MAE": mean_absolute_error(yt, yp),
                "RMSE": root_mean_squared_error(yt, yp)}

    tr = d.loc[X_train.index]
    te = d.loc[X_test.index]
    perf = pd.DataFrame({"Train": metrics(tr.wins, tr.predicted_wins), "Test": metrics(te.wins, te.predicted_wins)})
    coefs = pd.DataFrame({"coef": ols.params, "std_err": ols.bse, "p_value": ols.pvalues})
    corr_cols = ["wins", "off_rating", "def_rating", "net_rating", "pace", "sos", "attendance", "age",
                 "made_playoffs", "mov"]
    corr = d[corr_cols].corr()
    return d, perf, coefs, corr, ols


# ----------------------------------------------------------------------------------------------
# Starting lineups (lineups.ipynb)
# ----------------------------------------------------------------------------------------------
TEAM_ABBR = {
    "ATL": "Atlanta Hawks", "BKN": "Brooklyn Nets", "BOS": "Boston Celtics", "CHA": "Charlotte Hornets",
    "CHI": "Chicago Bulls", "CLE": "Cleveland Cavaliers", "DAL": "Dallas Mavericks", "DEN": "Denver Nuggets",
    "DET": "Detroit Pistons", "GS": "Golden State Warriors", "HOU": "Houston Rockets", "IND": "Indiana Pacers",
    "LAC": "LA Clippers", "LAL": "Los Angeles Lakers", "MEM": "Memphis Grizzlies", "MIA": "Miami Heat",
    "MIL": "Milwaukee Bucks", "MIN": "Minnesota Timberwolves", "NO": "New Orleans Pelicans", "NY": "New York Knicks",
    "OKC": "Oklahoma City Thunder", "ORL": "Orlando Magic", "PHI": "Philadelphia 76ers", "PHX": "Phoenix Suns",
    "POR": "Portland Trail Blazers", "SAC": "Sacramento Kings", "SA": "San Antonio Spurs", "TOR": "Toronto Raptors",
    "UTAH": "Utah Jazz", "WSH": "Washington Wizards",
}


def name_key(name):
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[.'\-]", " ", s)
    s = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", s)
    return " ".join(s.split())


def build_lineups(reg):
    reg = reg.copy()
    reg["name_key"] = reg["player_name"].map(name_key)
    arch = reg[["season", "name_key", "archetype", "low_minutes"]]

    lineups = pd.read_csv(TEAMS_DIR / "starting_lineups_NBA_teams.csv")
    starters = pd.read_csv(TEAMS_DIR / "starters_NBA_games.csv")
    lineups = lineups[lineups["team_abbreviation"].isin(TEAM_ABBR) & (lineups["season_type"] == 2)].copy()
    starters = starters[starters["team_abbreviation"].isin(TEAM_ABBR) & (starters["season_type"] == 2)].copy()
    lineups["team_name"] = lineups["team_abbreviation"].map(TEAM_ABBR)
    starters["name_key"] = starters["athlete_display_name"].map(name_key)
    starters = starters.merge(arch, on=["season", "name_key"], how="left")

    counts = (lineups.groupby(["season", "team_name", "starting_lineup"])
              .agg(starts=("game_id", "size"), wins=("team_winner", "sum")).reset_index())
    counts["team_games"] = counts.groupby(["season", "team_name"])["starts"].transform("sum")
    counts["lineup_w_pct"] = counts["wins"] / counts["starts"]

    top = (counts.sort_values(["starts", "wins"], ascending=False)
           .groupby(["season", "team_name"]).head(1).copy())
    top["share"] = top["starts"] / top["team_games"]

    long = top.assign(player=top["starting_lineup"].str.split(", ")).explode("player")
    long["name_key"] = long["player"].map(name_key)
    long = long.merge(arch, on=["season", "name_key"], how="left")
    mix = (pd.crosstab([long["season"], long["team_name"]], long["archetype"])
           .reindex(columns=ARCHETYPES, fill_value=0).reset_index())

    team_adv = pd.read_csv(TEAMS_DIR / "adv_stats_NBA_teams.csv")
    team_adv = team_adv[team_adv["season_type"] == "Regular Season"][["season", "team_name", "w_pct", "net_rating"]]
    top = (top.merge(mix, on=["season", "team_name"])
              .merge(team_adv, on=["season", "team_name"], how="left", validate="1:1"))
    top["tier"] = pd.qcut(top["net_rating"].rank(method="first"), 3,
                          labels=["Bottom third", "Middle third", "Top third"])

    game_mix = (starters.groupby(["game_id", "team_abbreviation", "team_winner", "season"])["archetype"]
                .value_counts().unstack(fill_value=0).reindex(columns=ARCHETYPES, fill_value=0).reset_index())
    rows = []
    for a in ARCHETYPES:
        g = game_mix.groupby(a)["team_winner"].agg(["mean", "size"]).reset_index()
        g.columns = ["Starters", "Win %", "Team-games"]
        g["Archetype"] = a
        rows.append(g)
    by_count = pd.concat(rows, ignore_index=True)
    by_count = by_count[by_count["Team-games"] >= 100]

    return {"top": top, "long": long, "counts": counts, "by_count": by_count,
            "n_team_games": len(lineups), "n_games": lineups["game_id"].nunique()}


# ----------------------------------------------------------------------------------------------
# Added for the dashboard (rubric: EDA, data prep, assumptions, dimensionality reduction)
# These are checks/views layered on the notebook models above, not changes to them.
# ----------------------------------------------------------------------------------------------
def data_inventory():
    """Row counts before and after each cleaning step, read live from the CSVs."""
    pb = pd.read_csv(PLAYERS_DIR / "base_stats_NBA_players.csv", usecols=["season_type", "min"])
    tb = pd.read_csv(TEAMS_DIR / "base_stats_NBA_teams.csv", usecols=["season_type"])
    lu = pd.read_csv(TEAMS_DIR / "starting_lineups_NBA_teams.csv", usecols=["team_abbreviation", "season_type"])
    st_ = pd.read_csv(TEAMS_DIR / "starters_NBA_games.csv", usecols=["team_abbreviation", "season_type"])
    lr = pd.read_csv(LINREG_CSV)
    return {
        "players_raw": len(pb), "players_reg": int((pb.season_type == "Regular Season").sum()),
        "players_500": int(((pb.season_type == "Regular Season") & (pb["min"] >= MIN_MINUTES)).sum()),
        "teams_raw": len(tb), "teams_reg": int((tb.season_type == "Regular Season").sum()),
        "lineups_raw": len(lu),
        "lineups_clean": int((lu.team_abbreviation.isin(TEAM_ABBR) & (lu.season_type == 2)).sum()),
        "starters_raw": len(st_),
        "starters_clean": int((st_.team_abbreviation.isin(TEAM_ABBR) & (st_.season_type == 2)).sum()),
        "linreg_rows": len(lr), "linreg_cols": lr.shape[1],
    }


def position_vs_archetype(reg):
    """Listed position (from game box scores) vs. fitted archetype, per starter appearance."""
    s = pd.read_csv(TEAMS_DIR / "starters_NBA_games.csv")
    s = s[s["team_abbreviation"].isin(TEAM_ABBR) & (s["season_type"] == 2)].copy()
    s["name_key"] = s["athlete_display_name"].map(name_key)
    r = reg.assign(name_key=reg["player_name"].map(name_key))[["season", "name_key", "archetype"]]
    s = s.merge(r, on=["season", "name_key"], how="inner")
    return pd.crosstab(s["athlete_position_abbreviation"], s["archetype"], normalize="index")


def linreg_diagnostics():
    """Assumption checks for the win-totals OLS + tracked alternatives (incl. the earlier 5-predictor version with MOV)."""
    from scipy import stats
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    d = pd.read_csv(LINREG_CSV)
    X, y = d[LINREG_FEATURES], d["wins"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    Xc = sm.add_constant(X_train)
    vif = pd.Series([variance_inflation_factor(Xc.values, i) for i in range(1, Xc.shape[1])],
                    index=LINREG_FEATURES, name="VIF")
    ols = sm.OLS(y_train, Xc).fit()
    resid, fitted = ols.resid, ols.fittedvalues
    (osm, osr), _ = stats.probplot(resid, dist="norm")
    shapiro_p = stats.shapiro(resid).pvalue
    from statsmodels.stats.diagnostic import het_breuschpagan
    bp_p = het_breuschpagan(resid, Xc)[1]

    X_train_all = d.loc[X_train.index]
    X_test_all = d.loc[X_test.index]
    rows = []
    for name, feats in [("Earlier version: + MOV (5 predictors)", LINREG_FEATURES + ["mov"]),
                        ("Final model (4 predictors)", LINREG_FEATURES),
                        ("Net rating only", ["net_rating"])]:
        X_train, X_test = X_train_all, X_test_all
        m = sm.OLS(y_train, sm.add_constant(X_train[feats])).fit()
        p = m.predict(sm.add_constant(X_test[feats]))
        rows.append({"Model": name, "Predictors": len(feats), "Adj. R² (train)": m.rsquared_adj,
                     "Test R²": r2_score(y_test, p), "Test MAE (wins)": mean_absolute_error(y_test, p),
                     "Max VIF": max(variance_inflation_factor(sm.add_constant(X_train[feats]).values, i)
                                    for i in range(1, len(feats) + 1)) if len(feats) > 1 else 1.0})
    return {"vif": vif, "fitted": fitted, "resid": resid, "qq": (osm, osr), "shapiro_p": shapiro_p,
            "bp_p": bp_p, "alternatives": pd.DataFrame(rows)}


def player_pca():
    """PCA on the same 12 standardized clustering features: how much structure, and a 2-D view of the archetypes."""
    from sklearn.decomposition import PCA
    reg = load_player_table()
    players = reg[reg["min"] >= MIN_MINUTES].reset_index(drop=True)
    X = players[FEATURES_FULL].dropna()
    Z = StandardScaler().fit_transform(X)
    pca = PCA().fit(Z)
    coords = pca.transform(Z)[:, :2]
    loadings = pd.DataFrame(pca.components_[:2].T, index=FEATURES_FULL, columns=["PC1", "PC2"])
    labels = _kmeans(K_FULL).fit_predict(Z)
    # does clustering on the top PCs recover the same groups?
    from sklearn.metrics import adjusted_rand_score
    k90 = int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), 0.90) + 1)
    lab_pca = _kmeans(K_FULL).fit_predict(pca.transform(Z)[:, :k90])
    out = players.loc[X.index, ["player_name", "season", "ppg"]].copy()
    out["PC1"], out["PC2"] = coords[:, 0], coords[:, 1]
    out["archetype"] = pd.Series(labels).map(ARCHETYPE_NAMES).values
    return {"evr": pca.explained_variance_ratio_, "coords": out, "loadings": loadings,
            "k90": k90, "ari": adjusted_rand_score(labels, lab_pca)}


def league_trends(reg, team):
    """Season-by-season league view: how the game has changed."""
    t = team.groupby("season").agg(fg3_rate=("fg3_rate", "mean"), pace=("pace", "mean"),
                                   efg_pct=("efg_pct", "mean"), pct_pts_2_pt_mr=("pct_pts_2_pt_mr", "mean"),
                                   pct_pts_paint=("pct_pts_paint", "mean")).reset_index()
    q = reg[~reg["low_minutes"]]
    mix = (q.groupby("season")["archetype"].value_counts(normalize=True)
           .rename("share").reset_index())
    return t, mix
