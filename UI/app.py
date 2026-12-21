import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from pytrends.request import TrendReq
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.metrics import mean_absolute_error, silhouette_score
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import grangercausalitytests

st.set_page_config(page_title="Google Search Analysis", layout="wide")


@st.cache_data(ttl=3600, show_spinner="Fetching Google Trends data...")
def fetch(kind, keywords):
    api = TrendReq(hl="en-US")
    api.build_payload(list(keywords), timeframe="today 5-y")
    if kind == "time":
        data = api.interest_over_time()
    else:
        data = api.interest_by_region(resolution="COUNTRY")
    if data.empty:
        raise ValueError("Google Trends returned no data.")
    if kind == "time":
        data = data[data["isPartial"].astype(str) != "True"]
        data = data.drop(columns="isPartial").astype(float)
    return data


def holt_winters(train, h):
    model = ExponentialSmoothing(train, trend="add", damped_trend=True, seasonal="add",
                                seasonal_periods=52, initialization_method="heuristic")
    return model.fit().forecast(h).clip(0, 100)


def overview(y, regions, keyword):
    st.plotly_chart(px.line(y, title="Interest over time"))
    top = regions.sort_values(keyword, ascending=False).head(15)
    st.plotly_chart(px.bar(top, y=keyword, title="Top 15 countries"))
    st.plotly_chart(px.choropleth(regions, locations=regions.index, locationmode="country names",
                                color=keyword, title="Interest by country"))
    st.caption("Scores are relative interest (0-100), not search counts.")


def forecast(y):
    weeks = st.slider("Weeks to forecast", 4, 26, 12)
    scores = []
    for back in [4 * weeks, 3 * weeks, 2 * weeks, weeks]:
        train = y.iloc[:-back]
        test = y.iloc[len(train):len(train) + weeks]
        scores.append([mean_absolute_error(test, holt_winters(train, weeks)),
                    mean_absolute_error(test, np.repeat(train.iloc[-1], weeks))])
    model_mae, naive_mae = np.mean(scores, axis=0)
    left, right = st.columns(2)
    left.metric("Holt-Winters error (MAE)", f"{model_mae:.2f}")
    right.metric("Naive error (MAE)", f"{naive_mae:.2f}")
    dates = pd.date_range(y.index[-1], periods=weeks + 1, freq="W-SUN")[1:]
    if model_mae < naive_mae:
        future = holt_winters(y, weeks)
        name = "Holt-Winters"
    else:
        future = pd.Series(y.iloc[-1], index=dates)
        name = "Naive"
    chart = pd.DataFrame({"History": y, name + " forecast": future})
    st.plotly_chart(px.line(chart))
    st.download_button("Download forecast", future.rename("forecast").to_csv(), "forecast.csv")


def anomalies(y):
    share = st.slider("Share of weeks to flag (%)", 1, 10, 3) / 100
    resid = STL(y, period=52, robust=True).fit().resid
    forest = IsolationForest(contamination=share, random_state=42)
    flagged = y[forest.fit_predict(resid.to_frame()) == -1]
    fig = px.line(y)
    fig.add_scatter(x=flagged.index, y=flagged, mode="markers", name="Anomaly",
                    marker={"color": "red", "size": 10})
    st.plotly_chart(fig)
    st.dataframe(pd.DataFrame({"interest": flagged, "residual": resid[flagged.index].round(1)}))


def clusters(regions):
    regions = regions[regions.sum(axis=1) > 0]
    X = StandardScaler().fit_transform(regions)
    fits = {}
    for k in range(2, min(7, len(np.unique(X, axis=0)))):
        labels = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(X)
        fits[k] = (silhouette_score(X, labels), labels)
    if not fits:
        st.info("Not enough country data to form clusters.")
        return
    best = max(fits, key=lambda k: fits[k][0])
    score, labels = fits[best]
    result = regions.assign(cluster=labels.astype(str))
    st.metric(f"Silhouette score ({best} clusters)", f"{score:.2f}")
    st.plotly_chart(px.choropleth(result, locations=result.index, locationmode="country names",
                                    color="cluster"))
    st.write("Average keyword split (%) per cluster")
    st.dataframe(result.groupby("cluster").mean().round(1))
    st.dataframe(result)


def lead_lag(trends):
    a = st.selectbox("First keyword", trends.columns, index=0)
    b = st.selectbox("Second keyword", [c for c in trends.columns if c != a])
    max_lag = st.slider("Maximum lag (weeks)", 1, 12, 8)
    # remove the yearly waves, then take weekly changes
    t = np.arange(len(trends))
    waves = [f(2 * np.pi * k * t / 52.18) for k in (1, 2, 3) for f in (np.sin, np.cos)]
    design = np.column_stack([np.ones(len(t)), t] + waves)
    weights = np.linalg.lstsq(design, trends.values, rcond=None)[0]
    changes = (trends - design[:, 2:] @ weights[2:]).diff().dropna()
    for leader, follower in [(a, b), (b, a)]:
        tests = grangercausalitytests(changes[[follower, leader]], maxlag=max_lag)
        p_values = {lag: res[0]["ssr_ftest"][1] for lag, res in tests.items()}
        lag = min(p_values, key=p_values.get)
        p = min(p_values[lag] * max_lag, 1)
        verdict = "may help predict" if p < 0.05 else "shows no clear sign of predicting"
        st.write(f"**{leader}** {verdict} **{follower}** (lag {lag} weeks, adjusted p = {p:.4f})")
    st.caption("This is not proof of cause. Treat borderline results with doubt.")


st.title("Google Search Analysis")
with st.sidebar.form("settings"):
    keyword = st.text_input("Main keyword", "AI")
    compare = st.text_input("Compare keywords (2-5, comma separated)",
                            "data science, artificial intelligence, machine learning")
    if st.form_submit_button("Analyze"):
        words = tuple(dict.fromkeys(w.strip() for w in compare.split(",") if w.strip()))
        if keyword.strip() and 2 <= len(words) <= 5:
            st.session_state.query = (keyword.strip(), words)
        else:
            st.session_state.pop("query", None)
            st.error("Enter a main keyword and 2 to 5 different comparison keywords.")

if "query" not in st.session_state:
    st.info("Choose keywords in the sidebar, then click Analyze.")
    st.stop()

keyword, words = st.session_state.query
try:
    series = fetch("time", (keyword,))[keyword].asfreq("W-SUN").interpolate()
    region = fetch("region", (keyword,))
    trends = fetch("time", words)
    word_regions = fetch("region", words)
except Exception as error:
    st.error(f"Could not get data: {error}. If it says 429, wait a while and try again.")
    st.stop()

tabs = st.tabs(["Overview", "Forecast", "Anomalies", "Country clusters", "Lead-lag"])
with tabs[0]:
    overview(series, region, keyword)
with tabs[1]:
    forecast(series)
with tabs[2]:
    anomalies(series)
with tabs[3]:
    clusters(word_regions)
with tabs[4]:
    lead_lag(trends)