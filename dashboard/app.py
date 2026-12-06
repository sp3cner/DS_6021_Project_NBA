"""DS 6021 Final Project dashboard: Personnel & Team Predictions (NBA).

Run from the repo root:  streamlit run dashboard/app.py
"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import models as M

st.set_page_config(page_title="NBA Personnel & Team Predictions", page_icon="🏀", layout="wide")

# ---------------------------------------------------------------- palette (validated, light mode)
# NBA logo colors: blue #1D428A, red #C8102E, white
BLUE, RED, INK, MUTED, GRID = "#1D428A", "#C8102E", "#1F2430", "#6B7280", "#E5E7EB"
ARCH_COLORS = dict(zip(M.ARCHETYPES, ["#C8102E", "#E0761A", "#2F6DB5", "#3E9A3A", "#9C6ADE", "#8B4A1E"]))
TIER_COLORS = {"Bottom third": "#BCC9E0", "Middle third": "#6D89BE", "Top third": BLUE}

st.markdown(f"""
<style>
  .block-container {{ padding-top: 2rem; max-width: 1300px; }}
  h1, h2, h3, h1 span, h2 span, h3 span {{ color: {BLUE} !important; }}
  .hero {{ background: {BLUE}; color: white; padding: 1.6rem 1.8rem; border-radius: 10px;
           border-left: 8px solid {RED}; margin-bottom: 1.2rem; }}
  .hero h1, .hero h1 span {{ color: white !important; margin: 0 0 .3rem 0; font-size: 2.1rem; }}
  .hero p {{ color: #D9E1F0; margin: 0; font-size: 1.05rem; }}
  .card {{ border: 1px solid {GRID}; border-top: 4px solid {RED}; border-radius: 8px;
           padding: 1rem 1.1rem; height: 100%; background: white; }}
  .card h4 {{ color: {BLUE}; margin: 0 0 .4rem 0; }}
  .card p, .card li {{ color: {INK}; font-size: .93rem; }}
  .chip {{ display:inline-block; padding: 2px 10px; border-radius: 999px; color: white;
           font-size: .8rem; font-weight: 600; margin: 2px 4px 2px 0; }}
  .takeaway {{ background: #FBE8EB; border-left: 4px solid {RED}; padding: .7rem 1rem;
               border-radius: 4px; margin: .5rem 0 1rem 0; color: {INK}; }}
  div[data-testid="stMetricValue"] {{ color: {BLUE}; }}
</style>
""", unsafe_allow_html=True)


def style(fig, height=420, legend=True):
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=10, r=10, t=50, b=10),
                      font=dict(color=INK), title_font=dict(color=BLUE, size=16),
                      showlegend=legend, legend=dict(orientation="h", y=-0.18, title=None))
    fig.update_xaxes(gridcolor=GRID, zerolinecolor="#C9CED6")
    fig.update_yaxes(gridcolor=GRID, zerolinecolor="#C9CED6")
    return fig


def chip(archetype):
    return f'<span class="chip" style="background:{ARCH_COLORS.get(archetype, MUTED)}">{archetype}</span>'


def takeaway(text):
    st.markdown(f'<div class="takeaway">{text}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------- cached model builds
@st.cache_resource(show_spinner="Clustering player-seasons…")
def get_archetypes():
    return M.fit_archetypes()


@st.cache_resource(show_spinner="Matching starting lineups…")
def get_lineups():
    return M.build_lineups(get_archetypes()[0])


@st.cache_resource(show_spinner="Building team table and win models…")
def get_team():
    df = M.load_team_table()
    df["ridge_pred_wpct"] = M.ridge_loso_predictions(df)
    wp = M.WinProbModel(df)
    df["logit_win_prob"] = wp.prob_rows(df)
    df["ridge_pred_wins"] = df["ridge_pred_wpct"] * df["gp"]
    return df, wp


@st.cache_resource(show_spinner="Comparing win models (leave-one-season-out)…")
def get_win_comparison():
    df, _ = get_team()
    return M.win_model_comparison(df), M.four_factor_importance(df)


@st.cache_resource(show_spinner="Fitting win-totals regression…")
def get_win_totals():
    return M.fit_win_totals()


@st.cache_resource(show_spinner="Running K = 1…10 diagnostics…")
def get_diagnostics():
    return M.cluster_diagnostics()


# ================================================================= PAGES
def page_overview():
    reg, profile, _, info = get_archetypes()
    team, _ = get_team()
    lu = get_lineups()
    wt, wt_perf, *_ = get_win_totals()
    (scores, baseline), _ = get_win_comparison()
    ridge = scores[(scores.Model == "Ridge") & (scores.Features == "Four factors (8)")].iloc[0]

    st.markdown("""
    <div class="hero">
      <h1>How do we use statistics to win games in the NBA?</h1>
      <p>DS 6021 Final Project · Personnel &amp; Team Predictions · Matthew Balison, Spencer Crandall, Aidan Dowd, Jackson Haiz</p>
    </div>""", unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Player-seasons", f"{info['n_player_seasons']:,}", help="2016-17 → 2025-26, 500+ minutes")
    c2.metric("Team-seasons", f"{len(team):,}", help="2016-17 → 2025-26 regular seasons")
    c3.metric("Lineup team-games", f"{lu['n_team_games']:,}", help="Starting lineups, 2020-21 → 2025-26")
    c4.metric("Win-model error", f"±{ridge['Test MAE (wins)']:.1f} W",
              help=f"Ridge four-factor model on held-out seasons, vs ±{baseline:.1f} wins guessing the average")

    st.markdown("### Why this project")
    st.write(
        "Data science is now everywhere in sports. As students in the sports data science program and NBA fans, "
        "we wanted to understand **what makes teams win**, and **how analytics has changed the way the game is played**: "
        "seven-footers shoot threes, power forwards dribble like guards, and teams chase layups and threes. "
        "We walk through how a front office could use team and player statistics to forecast performance, "
        "from a team's win total down to the play-style of each player in its starting five."
    )

    st.markdown("### Three models, one question")
    a, b, c = st.columns(3)
    with a:
        st.markdown(f"""<div class="card"><h4>1 · Win totals (linear regression)</h4>
        <p>OLS on strength of schedule, pace, net rating, age and margin of victory for 150 team-seasons (2021-22 → 2025-26).</p>
        <ul><li>Test R² <b>{wt_perf.loc['R²','Test']:.3f}</b></li>
        <li>Test MAE <b>{wt_perf.loc['MAE','Test']:.1f} wins</b></li></ul></div>""", unsafe_allow_html=True)
    with b:
        st.markdown(f"""<div class="card"><h4>2 · Win probability (ridge + logistic)</h4>
        <p>Dean Oliver's four factors on offense and defense, 300 team-seasons. Ridge predicts win %, logistic gives per-game win probability.</p>
        <ul><li>Held-out 2025-26 R² <b>{ridge['Test R²']:.3f}</b></li>
        <li>Shooting (eFG%) on both ends drives most of it</li></ul></div>""", unsafe_allow_html=True)
    with c:
        st.markdown(f"""<div class="card"><h4>3 · Player archetypes (KMeans) → lineups</h4>
        <p>12 standardized play-style rates cluster players into 6 modern roles, then we look at which mixes winning teams start.</p>
        <ul><li>K = 6 archetypes, silhouette {info['silhouette']:.2f}</li>
        <li>Top teams start more creators + spot-up shooters</li></ul></div>""", unsafe_allow_html=True)

    st.markdown("### Key takeaways")
    takeaway("<b>Efficiency wins.</b> A one-SD better eFG% is worth about +7.7 wins; holding opponents one SD lower is worth about +6.6. "
             "Turnovers and rebounding matter, but far less.")
    takeaway("<b>Positions are outdated.</b> Clusters cut across listed positions: Embiid and Markkanen share a role, "
             "and Curry's best seasons group with Durant's rather than other point guards.")
    takeaway("<b>Winning lineups are built around creators.</b> Top-third teams start ~1.5 on-ball creators and ~0.9 spot-up shooters, "
             "and fewer self-created mid-range shot-makers. Their most common lineup also starts twice as often (37% vs 19% of games).")

    st.markdown("### The data")
    st.dataframe(pd.DataFrame([
        ["Player stats (base, advanced, scoring, usage)", "NBA stats via R packages", "Player-season", "2016-17 → 2025-26", "Clustering"],
        ["Team stats (base, opponent, advanced, four factors, scoring)", "NBA stats via R packages", "Team-season", "2016-17 → 2025-26", "Win probability"],
        ["Team advanced stats + playoffs", "BoxScore Lab / season tables", "Team-season", "2021-22 → 2025-26", "Win totals"],
        ["Starting lineups & starters", "Game box scores", "Team-game", "2020-21 → 2025-26", "Lineup analysis"],
    ], columns=["Dataset", "Source", "One row =", "Seasons", "Used for"]), hide_index=True, use_container_width=True)


# ----------------------------------------------------------------
def tab_win_totals():
    d, perf, coefs, corr, ols = get_win_totals()
    st.markdown("**Question:** can a handful of season-level stats predict how many games a team wins? "
                "Ordinary least squares, 80/20 train/test split (`random_state=42`), 150 team-seasons.")
    c = st.columns(4)
    c[0].metric("Test R²", f"{perf.loc['R²','Test']:.3f}")
    c[1].metric("Test MAE", f"{perf.loc['MAE','Test']:.2f} wins")
    c[2].metric("Test RMSE", f"{perf.loc['RMSE','Test']:.2f} wins")
    c[3].metric("Train R²", f"{perf.loc['R²','Train']:.3f}")

    l, r = st.columns([3, 2])
    with l:
        lim = [d.wins.min() - 3, d.wins.max() + 3]
        fig = px.scatter(d, x="wins", y="predicted_wins", color="split",
                         color_discrete_map={"Train": "#9AA8C2", "Test": RED},
                         hover_name="team_name", hover_data={"season": True, "residual": ":.1f", "split": False},
                         labels={"wins": "Actual wins", "predicted_wins": "Predicted wins"},
                         title="Actual vs predicted wins")
        fig.add_trace(go.Scatter(x=lim, y=lim, mode="lines", line=dict(color=MUTED, dash="dot", width=1.5),
                                 name="Perfect prediction", hoverinfo="skip"))
        fig.update_traces(marker=dict(size=9, line=dict(width=1, color="white")), selector=dict(mode="markers"))
        st.plotly_chart(style(fig, 440), use_container_width=True)
    with r:
        show = coefs.drop("const").copy()
        show.index.name = "Predictor"
        st.markdown("**OLS coefficients** (wins per 1-unit change)")
        st.dataframe(show.style.format({"coef": "{:+.3f}", "std_err": "{:.3f}", "p_value": "{:.3f}"}),
                     use_container_width=True)
        st.caption("Net rating and margin of victory are almost perfectly correlated (r ≈ 1.00), so their individual "
                   "coefficients split one effect and their signs/p-values shouldn't be read alone. The prediction "
                   "accuracy is unaffected.")

    fig = px.imshow(corr.round(2), text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                    aspect="auto", title="Correlation matrix used to screen predictors for multicollinearity")
    st.plotly_chart(style(fig, 470, legend=False), use_container_width=True)


def tab_win_prob():
    team, wp = get_team()
    (scores, baseline), imp = get_win_comparison()
    st.markdown("**Question:** which team stats actually drive winning? Train on 2016-17 → 2023-24, test on the "
                "two most recent seasons, and also cross-validate leaving one season out at a time (LOSO).")

    l, r = st.columns([3, 2])
    with l:
        s = imp.sort_values("wins_per_SD")
        fig = go.Figure(go.Bar(
            x=s.wins_per_SD, y=s.label, orientation="h",
            marker_color=[BLUE if v > 0 else RED for v in s.wins_per_SD],
            text=[f"{v:+.1f}" for v in s.wins_per_SD], textposition="outside",
            hovertemplate="%{y}: %{x:+.2f} wins per +1 SD<extra></extra>"))
        fig.add_vline(x=0, line_color=MUTED, line_width=1)
        fig.update_layout(title="Four factors: wins per 82 games for +1 SD in the stat",
                          xaxis_title="Wins (blue helps, red hurts)")
        st.plotly_chart(style(fig, 420, legend=False), use_container_width=True)
    with r:
        st.markdown("**Model comparison**")
        st.dataframe(scores.style.format({c: "{:.3f}" for c in ["Test R²", "LOSO R²"]} |
                                         {c: "{:.2f}" for c in ["Test MAE (wins)", "LOSO MAE (wins)"]})
                     .highlight_max(subset=["Test R²", "LOSO R²"], color="#DCE5F5")
                     .highlight_min(subset=["Test MAE (wins)", "LOSO MAE (wins)"], color="#DCE5F5"),
                     hide_index=True, use_container_width=True)
        st.caption(f"Baseline (always predict the training average): off by {baseline:.1f} wins. "
                   "Ridge on just the 8 four factors is the most accurate and the simplest.")

    takeaway("Shooting efficiency on both ends (own eFG% and opponent eFG%) accounts for nearly all of the predictive "
             "power: permuting either one drops R² by 0.4–0.5, while every other factor drops it by under 0.05.")

    ee = np.linspace(0.49, 0.58, 50)
    oo = np.linspace(0.48, 0.58, 50)
    Z = np.array([[wp.prob(efg_pct=e, opp_efg_pct=o) for e in ee] for o in oo])
    fig = go.Figure(go.Contour(x=ee, y=oo, z=Z, colorscale="RdBu", zmin=0.15, zmax=0.85,
                               contours=dict(start=0.2, end=0.85, size=0.05),
                               colorbar=dict(title="Win prob", tickformat=".0%"),
                               hovertemplate="Own eFG %{x:.1%}<br>Opp eFG %{y:.1%}<br>Win prob %{z:.0%}<extra></extra>"))
    fig.add_trace(go.Scatter(x=team.efg_pct, y=team.opp_efg_pct, mode="markers",
                             marker=dict(size=6, color=INK, opacity=0.45),
                             text=team.team_name + " (" + team.season.astype(str) + ")",
                             hovertemplate="%{text}<extra></extra>", name="Actual team-seasons"))
    fig.update_yaxes(autorange="reversed", title="Opponent eFG% (better defense at top)", tickformat=".0%")
    fig.update_xaxes(title="Own eFG%", tickformat=".0%")
    fig.update_layout(title="Logistic win probability by shooting efficiency (all other factors at league average)")
    st.plotly_chart(style(fig, 520, legend=False), use_container_width=True)
    best = team[team.w_pct >= 0.75]
    st.caption(f"Only {len(best)} of {len(team)} team-seasons won 75%+ of their games; no single factor alone gets a "
               "league-average team to a 75% win probability. Try combinations on the **Win Probability Lab** page.")


def tab_clustering():
    reg, profile, centers_z, info = get_archetypes()
    diag = get_diagnostics()
    st.markdown("**Question:** can a few play-style profiles describe how players actually play, regardless of listed position? "
                "One row = one player's regular season with 500+ minutes; 12 standardized rate/share features; KMeans with 20 starts.")
    if not info["names_ok"]:
        st.warning("Cluster sizes differ from clustering.ipynb; archetype names may be mismatched. Re-check the names.")

    l, r = st.columns(2)
    with l:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=diag.K, y=diag.Silhouette, mode="lines+markers", line=dict(color=BLUE, width=2),
                                 marker=dict(size=8), name="Silhouette"))
        fig.add_vline(x=6, line_dash="dot", line_color=RED, annotation_text="K = 6 chosen")
        fig.update_layout(title="Silhouette by K (12 features)", xaxis_title="K", yaxis_title="Silhouette")
        st.plotly_chart(style(fig, 330, legend=False), use_container_width=True)
    with r:
        fig = go.Figure(go.Scatter(x=diag.K, y=diag.Inertia, mode="lines+markers", line=dict(color=BLUE, width=2),
                                   marker=dict(size=8)))
        fig.add_vline(x=6, line_dash="dot", line_color=RED)
        fig.update_layout(title="Elbow: inertia by K", xaxis_title="K", yaxis_title="Inertia (WCSS)")
        st.plotly_chart(style(fig, 330, legend=False), use_container_width=True)
    st.caption("Silhouette peaks at K = 2 (bigs vs. everyone else) and there's no sharp elbow: play styles form a continuum. "
               "K = 6 is the smallest K where every group has a distinct basketball meaning.")

    zc = centers_z.T.copy()
    zc.index = zc.index.map(M.FEATURE_LABELS)
    fig = px.imshow(zc, text_auto=".1f", color_continuous_scale="RdBu_r", zmin=-2, zmax=2, aspect="auto",
                    labels=dict(color="z-score", x="", y=""),
                    title="What defines each archetype: cluster centers in SDs from league average")
    st.plotly_chart(style(fig, 520, legend=False), use_container_width=True)

    cols = st.columns(3)
    qual = reg[~reg.low_minutes]
    for i, a in enumerate(M.ARCHETYPES):
        ex = qual[qual.archetype == a].sort_values("ppg", ascending=False).drop_duplicates("player_name").head(4)
        with cols[i % 3]:
            st.markdown(f"""<div class="card" style="border-top-color:{ARCH_COLORS[a]};margin-bottom:.8rem">
            <h4>{a}</h4><p>{M.ARCHETYPE_BLURBS[a]}</p>
            <p style="color:{MUTED};font-size:.85rem"><b>{int(profile.loc[a,'player_seasons'])}</b> player-seasons ·
            e.g. {', '.join(ex.player_name)}</p></div>""", unsafe_allow_html=True)

    c1, c2 = st.columns([1, 3])
    feats = list(M.FEATURE_LABELS)
    with c1:
        xf = st.selectbox("X axis", feats, index=feats.index("pct_fga_3_pt"), format_func=M.FEATURE_LABELS.get)
        yf = st.selectbox("Y axis", feats, index=feats.index("ast_pct"), format_func=M.FEATURE_LABELS.get)
        seasons = st.multiselect("Seasons", sorted(qual.season.unique()), default=[qual.season.max()])
    with c2:
        sub = qual[qual.season.isin(seasons)] if seasons else qual
        fig = px.scatter(sub, x=xf, y=yf, color="archetype", color_discrete_map=ARCH_COLORS,
                         category_orders={"archetype": M.ARCHETYPES}, hover_name="label",
                         hover_data={"ppg": ":.1f", "team_abbreviation": True, xf: ":.3f", yf: ":.3f", "archetype": False},
                         labels={xf: M.FEATURE_LABELS[xf], yf: M.FEATURE_LABELS[yf]},
                         title="12-feature archetypes shown on two of the features")
        fig.update_traces(marker=dict(size=8, opacity=0.8, line=dict(width=1, color="white")))
        st.plotly_chart(style(fig, 480), use_container_width=True)


def tab_lineups():
    lu = get_lineups()
    top, by_count = lu["top"], lu["by_count"]
    st.markdown("**Question:** do winning teams build their starting lineups differently? For each team-season (2020-21 → 2025-26) "
                "we take the most common starting five, tag each starter with their archetype, and split teams into thirds by net rating.")

    mix = top.groupby("tier", observed=True)[M.ARCHETYPES].mean().reset_index().melt(
        id_vars="tier", var_name="Archetype", value_name="Avg starters")
    fig = px.bar(mix, x="Archetype", y="Avg starters", color="tier", barmode="group",
                 color_discrete_map=TIER_COLORS, category_orders={"Archetype": M.ARCHETYPES},
                 title="Archetype mix of each team's most common starting five, by net-rating tier",
                 hover_data={"Avg starters": ":.2f"})
    fig.update_layout(bargap=0.25, bargroupgap=0.08, xaxis_title=None)
    fig.update_traces(marker_line_width=0)
    st.plotly_chart(style(fig, 440), use_container_width=True)

    share = top.groupby("tier", observed=True)["share"].mean()
    c = st.columns(3)
    for col, t in zip(c, share.index):
        col.metric(f"{t} · continuity", f"{share[t]:.0%}", help="Share of games started by the team's most common five")
    takeaway("Top-third teams start more <b>on-ball creators</b> (1.48 vs 1.15) and <b>spot-up shooters</b> (0.88 vs 0.63), "
             "and fewer three-level shot-makers. Total bigs and total creators barely change; what changes is <i>which kind</i>. "
             "Continuity is the biggest gap of all.")

    fig = px.line(by_count, x="Starters", y="Win %", color="Archetype", markers=True,
                  color_discrete_map=ARCH_COLORS, category_orders={"Archetype": M.ARCHETYPES},
                  hover_data={"Team-games": ":,", "Win %": ":.1%"},
                  title="Every regular-season game: win % by number of starters of each archetype")
    fig.add_hline(y=0.5, line_dash="dot", line_color=MUTED)
    fig.update_traces(line_width=2, marker_size=8)
    fig.update_xaxes(dtick=1, title="Starters of this archetype in the game")
    fig.update_yaxes(tickformat=".0%")
    st.plotly_chart(style(fig, 440), use_container_width=True)
    st.caption("Cells with 100+ team-games. This shows which archetypes winning teams start, not that an archetype causes "
               "winning; creators are often simply the best players on good teams.")


def page_models():
    st.title("Models & Performance")
    t1, t2, t3, t4 = st.tabs(["① Win totals · Linear regression", "② Win probability · Ridge & logistic",
                              "③ Player archetypes · Clustering", "④ Lineups × archetypes"])
    with t1:
        tab_win_totals()
    with t2:
        tab_win_prob()
    with t3:
        tab_clustering()
    with t4:
        tab_lineups()


# ----------------------------------------------------------------
def page_team():
    st.title("Team Explorer")
    team, wp = get_team()
    wt = get_win_totals()[0]
    reg = get_archetypes()[0]
    lu = get_lineups()

    c1, c2 = st.columns([1, 2])
    season = c1.selectbox("Season", sorted(team.season.unique(), reverse=True),
                          format_func=lambda s: f"{s-1}-{str(s)[-2:]}")
    season_df = team[team.season == season].sort_values("w", ascending=False)
    name = c2.selectbox("Team", season_df.team_name)
    row = season_df[season_df.team_name == name].iloc[0]
    jack = wt[(wt.season_end == season) & (wt.team_name == name)]

    st.markdown(f"## {name} · {season-1}-{str(season)[-2:]}")
    m = st.columns(5)
    m[0].metric("Actual record", f"{int(row.w)}-{int(row.l)}")
    m[1].metric("Ridge pred. wins", f"{row.ridge_pred_wins:.1f}", f"{row.ridge_pred_wins - row.w:+.1f} vs actual",
                delta_color="off", delta_arrow="off", help="Four-factor ridge model fit without this season (leave-one-season-out).")
    m[2].metric("Win prob. vs avg", f"{row.logit_win_prob:.0%}",
                help="Logistic four-factor model: chance to beat a league-average opponent in one game.")
    if len(jack):
        j = jack.iloc[0]
        m[3].metric("Lin-reg pred. wins", f"{j.predicted_wins:.1f}", f"{j.split} set", delta_color="off", delta_arrow="off")
    else:
        m[3].metric("Lin-reg pred. wins", "—", help="Win-totals model covers 2021-22 → 2025-26")
    m[4].metric("Net rating", f"{row.net_rating:+.1f}")

    l, r = st.columns([3, 2])
    with l:
        ff = pd.DataFrame({"stat": M.FOUR_FACTORS, "label": [M.FACTOR_LABELS[f] for f in M.FOUR_FACTORS],
                           "value": [row[f] for f in M.FOUR_FACTORS]})
        ff["league_pct"] = [(team[f] <= row[f]).mean() for f in M.FOUR_FACTORS]
        good_high = {"efg_pct", "oreb_pct", "fta_rate", "opp_tov_pct"}
        ff["goodness"] = [p if f in good_high else 1 - p for f, p in zip(ff.stat, ff.league_pct)]
        fig = go.Figure(go.Bar(
            x=ff.goodness, y=ff.label, orientation="h",
            marker_color=[BLUE if g >= 0.5 else RED for g in ff.goodness],
            text=[f"{v:.3f}" for v in ff.value], textposition="outside",
            hovertemplate="%{y}: better than %{x:.0%} of team-seasons<extra></extra>"))
        fig.add_vline(x=0.5, line_dash="dot", line_color=MUTED)
        fig.update_xaxes(range=[0, 1.12], tickformat=".0%", title="Percentile vs all 300 team-seasons (higher = better)")
        fig.update_yaxes(autorange="reversed")
        fig.update_layout(title="Four factors scorecard (label = actual value)")
        st.plotly_chart(style(fig, 400, legend=False), use_container_width=True)
    with r:
        ss = season_df.copy()
        fig = px.scatter(ss, x="ridge_pred_wins", y="w", hover_name="team_name",
                         labels={"ridge_pred_wins": "Predicted wins (ridge)", "w": "Actual wins"},
                         title="Every team this season")
        fig.update_traces(marker=dict(size=9, color="#9AA8C2", line=dict(width=1, color="white")))
        fig.add_trace(go.Scatter(x=[row.ridge_pred_wins], y=[row.w], mode="markers+text", text=[name.split()[-1]],
                                 textposition="top center", marker=dict(size=15, color=RED, line=dict(width=2, color="white")),
                                 hoverinfo="skip"))
        lim = [ss[["w", "ridge_pred_wins"]].min().min() - 3, ss[["w", "ridge_pred_wins"]].max().max() + 3]
        fig.add_trace(go.Scatter(x=lim, y=lim, mode="lines", line=dict(color=MUTED, dash="dot", width=1.5), hoverinfo="skip"))
        st.plotly_chart(style(fig, 400, legend=False), use_container_width=True)

    st.markdown("### Most common starting five")
    top = lu["top"]
    t = top[(top.season == season) & (top.team_name == name)]
    if len(t):
        t = t.iloc[0]
        lg = lu["long"]
        five = lg[(lg.season == season) & (lg.team_name == name)]
        st.markdown(" ".join(f"<b>{p}</b> {chip(a)}" for p, a in zip(five.player, five.archetype)), unsafe_allow_html=True)
        st.caption(f"Started {int(t.starts)} of {int(t.team_games)} games ({t.share:.0%}), went {int(t.wins)}-{int(t.starts - t.wins)} "
                   f"({t.wins / t.starts:.0%}). League tier by net rating: {t.tier}.")
    else:
        st.info("Starting-lineup data covers 2020-21 → 2025-26.")

    st.markdown("### Roster archetypes")
    roster = reg[(reg.season == season) & (reg.team_id == row.team_id)].sort_values("min", ascending=False)
    if len(roster):
        cnt = roster[~roster.low_minutes].archetype.value_counts().reindex(M.ARCHETYPES, fill_value=0)
        st.markdown(" ".join(f"{chip(a)} ×{n}" for a, n in cnt.items() if n), unsafe_allow_html=True)
        show = roster[["player_name", "archetype", "gp", "min_pg", "ppg", "rpg", "apg", "ts_pct", "usg_pct", "low_minutes"]]
        st.dataframe(show.rename(columns={"player_name": "Player", "archetype": "Archetype", "gp": "GP", "min_pg": "MPG",
                                          "ppg": "PPG", "rpg": "RPG", "apg": "APG", "ts_pct": "TS%", "usg_pct": "USG%",
                                          "low_minutes": "<500 min"})
                     .style.format({"MPG": "{:.1f}", "PPG": "{:.1f}", "RPG": "{:.1f}", "APG": "{:.1f}",
                                    "TS%": "{:.1%}", "USG%": "{:.1%}"}),
                     hide_index=True, use_container_width=True, height=420)
        st.caption("Players are listed with the team they finished the season with. Players under 500 minutes were "
                   "assigned to the nearest archetype center but weren't used to fit the clusters.")


# ----------------------------------------------------------------
def page_players():
    st.title("Player Explorer")
    reg, profile, centers_z, info = get_archetypes()
    names = reg.groupby("player_name")["min"].sum().sort_values(ascending=False).index.tolist()
    default = names.index("Nikola Jokić") if "Nikola Jokić" in names else 0
    name = st.selectbox("Player", names, index=default)
    p = reg[reg.player_name == name].sort_values("season")

    latest = p.iloc[-1]
    c = st.columns(4)
    c[0].markdown(f'<p style="font-size:.875rem;margin-bottom:.4rem">Latest archetype</p>{chip(latest.archetype)}',
                  unsafe_allow_html=True)
    c[1].metric("Seasons in data", len(p))
    c[2].metric("Distinct archetypes", p.archetype.nunique())
    sil = latest.silhouette
    c[3].metric("Archetype fit (silhouette)", "—" if pd.isna(sil) else f"{sil:.2f}",
                help="Near 1 = clearly in this archetype; near 0 or negative = between archetypes (e.g. Giannis, Jokić).")

    l, r = st.columns([3, 2])
    with l:
        fig = px.scatter(p, x="season", y="ppg", color="archetype", color_discrete_map=ARCH_COLORS,
                         category_orders={"archetype": M.ARCHETYPES},
                         hover_data={"team_abbreviation": True, "min_pg": ":.1f", "silhouette": ":.2f", "archetype": True},
                         labels={"ppg": "Points per game", "season": "Season (year it ends)"},
                         title="Career path: scoring and archetype by season")
        fig.add_trace(go.Scatter(x=p.season, y=p.ppg, mode="lines", line=dict(color="#C9CED6", width=2),
                                 hoverinfo="skip", showlegend=False))
        fig.data = fig.data[-1:] + fig.data[:-1]
        fig.update_traces(marker=dict(size=14, line=dict(width=2, color="white")), selector=dict(mode="markers"))
        fig.update_xaxes(dtick=1)
        st.plotly_chart(style(fig, 400), use_container_width=True)
    with r:
        season = st.selectbox("Season profile", p.season.tolist()[::-1])
        s = p[p.season == season].iloc[0]
        z = (s[M.FEATURES_FULL].astype(float).values - info["scaler_mean"]) / info["scaler_scale"]
        center = centers_z.loc[s.archetype].values
        labels = [M.FEATURE_LABELS[f] for f in M.FEATURES_FULL]
        fig = go.Figure()
        fig.add_trace(go.Bar(y=labels, x=center, orientation="h", name=f"{s.archetype} center",
                             marker_color=ARCH_COLORS[s.archetype], opacity=0.35))
        fig.add_trace(go.Scatter(y=labels, x=z, mode="markers", name=name,
                                 marker=dict(size=11, color=BLUE, line=dict(width=2, color="white"))))
        fig.add_vline(x=0, line_color=MUTED, line_width=1)
        fig.update_yaxes(autorange="reversed")
        fig.update_layout(title=f"{season} profile vs archetype center", xaxis_title="SDs from league average")
        st.plotly_chart(style(fig, 460), use_container_width=True)

    st.dataframe(p[["season", "team_abbreviation", "archetype", "gp", "min_pg", "ppg", "rpg", "apg", "ts_pct", "usg_pct", "silhouette"]]
                 .rename(columns={"season": "Season", "team_abbreviation": "Team", "archetype": "Archetype", "gp": "GP",
                                  "min_pg": "MPG", "ppg": "PPG", "rpg": "RPG", "apg": "APG", "ts_pct": "TS%",
                                  "usg_pct": "USG%", "silhouette": "Fit"})
                 .style.format({"MPG": "{:.1f}", "PPG": "{:.1f}", "RPG": "{:.1f}", "APG": "{:.1f}", "TS%": "{:.1%}",
                                "USG%": "{:.1%}", "Fit": "{:.2f}"}, na_rep="<500 min"),
                 hide_index=True, use_container_width=True)


# ----------------------------------------------------------------
def page_lab():
    st.title("Win Probability Lab")
    team, wp = get_team()
    st.write("Set a team's four factors and see the logistic model's chance of beating a league-average opponent, "
             "plus the implied wins over 82 games. Sliders start at league average and span the real range of team-seasons.")

    preset = st.selectbox("Start from a real team-season (optional)",
                          ["League average"] + [f"{r.team_name} ({r.season})" for r in
                                                team.sort_values(["season", "w"], ascending=[False, False]).itertuples()])
    if preset == "League average":
        base = wp.league_avg
    else:
        nm, yr = preset.rsplit(" (", 1)
        base = team[(team.team_name == nm) & (team.season == int(yr[:-1]))].iloc[0][M.FOUR_FACTORS]

    vals = {}
    cols = st.columns(2)
    cols[0].markdown("**Offense**")
    cols[1].markdown("**Defense (opponent)**")
    for i, f in enumerate(M.FOUR_FACTORS):
        lo, hi = float(team[f].min()), float(team[f].max())
        pad = (hi - lo) * 0.1
        vals[f] = cols[0 if i < 4 else 1].slider(M.FACTOR_LABELS[f], round(lo - pad, 3), round(hi + pad, 3),
                                                  float(round(base[f], 3)), 0.001, format="%.3f", key=f"{preset}-{f}")
    p = wp.prob(**vals)
    c = st.columns(3)
    c[0].metric("Win probability", f"{p:.1%}")
    c[1].metric("Implied wins (82 games)", f"{p * 82:.1f}")
    c[2].metric("vs league average", f"{(p - 0.5) * 82:+.1f} wins")

    fig = go.Figure(go.Indicator(mode="gauge+number", value=p * 100, number=dict(suffix="%", font=dict(color=BLUE)),
                                 gauge=dict(axis=dict(range=[0, 100]), bar=dict(color=BLUE, thickness=0.3),
                                            steps=[dict(range=[0, 50], color="#EEF2F9"), dict(range=[50, 75], color="#DAE2F1"),
                                                   dict(range=[75, 100], color="#C3D0E8")],
                                            threshold=dict(line=dict(color=RED, width=3), value=75))))
    st.plotly_chart(style(fig, 280, legend=False), use_container_width=True)
    st.caption("Red line = 75% (a ~62-win pace). Only 9 of 300 team-seasons since 2016-17 got there.")


pg = st.navigation([
    st.Page(page_overview, title="Overview", icon="🏀", default=True),
    st.Page(page_models, title="Models & Performance", icon="📈", url_path="models"),
    st.Page(page_team, title="Team Explorer", icon="🏟️", url_path="teams"),
    st.Page(page_players, title="Player Explorer", icon="⛹️", url_path="players"),
    st.Page(page_lab, title="Win Probability Lab", icon="🎛️", url_path="lab"),
])
with st.sidebar:
    st.caption("DS 6021 · Fall 2026\n\nMatthew Balison · Spencer Crandall · Aidan Dowd · Jackson Haiz")
pg.run()
