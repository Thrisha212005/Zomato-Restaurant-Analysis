import joblib, pandas as pd, streamlit as st
from prep import load, prepare, restaurants, cuisines, clean_text, ASPECTS, report_card, cluster

st.set_page_config("Zomato Hyderabad", layout="wide")
data = st.cache_data(lambda: prepare(*load()))
d = data()
st.title("Zomato Restaurant Insights: Hyderabad Case Study")
st.caption("Historical reviews. Topics come from keywords; online-delivery availability is not verified.")
clusters, profile = cluster(restaurants(d))   # fitted on all restaurants, before any filter
st.caption("The same pipeline could be applied to other cities once their data is available.")
seg = st.sidebar.multiselect("Price segment", ["Budget", "Mid", "Premium"])
cui = st.sidebar.selectbox("Cuisine", ["All"] + sorted(cuisines(d).index))
if seg: d = d[d.Segment.isin(seg)]
if cui != "All": d = d[d.Cuisines.str.split(", ").map(lambda x: cui in x)]
if d.empty: st.warning("No restaurants match these filters."); st.stop()
R = restaurants(d)
t1, t2, t3, t4, t5, t6 = st.tabs(["Overview", "Cuisine and cost", "Reviews", "Predict and recommend", "Restaurant report card", "Clusters"])
with t1:
    a, b, c = st.columns(3)
    a.metric("Restaurants", len(R)); b.metric("Reviews", len(d)); c.metric("Average rating", f"{d.Rating.mean():.2f}")
    st.subheader("Rating distribution"); st.bar_chart(d.Rating.value_counts().sort_index())
    st.subheader("Restaurants by price segment"); st.bar_chart(d.groupby("Segment", observed=True).Restaurant.nunique())
with t2:
    st.subheader("Cuisine popularity"); st.bar_chart(cuisines(d).Restaurants.nlargest(12))
    st.subheader("Cost against rating"); st.scatter_chart(R, x="Cost", y="Rating")
with t3:
    st.subheader("Review keyword mentions by topic (Delivery = mentions, not availability)"); st.bar_chart(pd.Series({k: d[k].mean() for k in ASPECTS}))
    st.subheader("Most recent low ratings in the dataset"); st.dataframe(d[d.Rating <= 2].nlargest(20, "Time")[["Restaurant", "Rating", "Review"]], hide_index=True)
with t4:
    st.subheader("Top restaurants for your filters")
    st.dataframe(R.nlargest(10, "Score")[["Restaurant", "Score", "Reviews", "Cost", "Cuisines"]].round(2), hide_index=True)
    st.subheader("Does this review need a follow-up?")
    st.caption("Predicts a rating-defined negative review (below 4 stars), not human-labelled sentiment.")
    text = st.text_area("Review", "The food was cold and the service was slow.")
    th = st.slider("Follow-up threshold", .1, .9, .5)
    if clean_text(text):
        p = joblib.load("sentiment_model.joblib").predict_proba([clean_text(text)])[0, 1]
        st.metric("Chance the review is negative", f"{p:.0%}"); st.write("Follow up" if p >= th else "No follow-up needed")
with t5:
    name = st.selectbox("Restaurant", sorted(R.Restaurant))
    c = report_card(d, name)   # benchmark = reviews matching the sidebar filters
    st.bar_chart(c[["This restaurant", "All restaurants"]], stack=False)
    st.caption("Share of reviews mentioning each topic that are negative (rating below 4). The benchmark follows the sidebar filters. Delivery means keyword mentions.")
    st.dataframe(c.round(2))
    weak = c[(c.Mentions >= 10) & (c.Gap > 0)]
    if len(weak): st.warning(f"Look at {weak.Gap.idxmax().lower()} first: it trails the benchmark most.")
    else: st.success("No topic with 10+ mentions is worse than the benchmark.")
with t6:
    st.subheader("Cluster profiles (all restaurants)")
    st.caption("K-Means, k = 5. Cuisine columns show the share of restaurants serving it. Groups overlap.")
    st.dataframe(profile)
    st.subheader("Assignments for your filters")
    st.dataframe(clusters[clusters.Restaurant.isin(R.Restaurant)][["Restaurant", "Cluster", "Rating", "Cost", "Cuisines"]].sort_values("Cluster").round(2), hide_index=True)
