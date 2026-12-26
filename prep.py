"""Loading, cleaning and merging, shared by the notebook, dashboard and tests."""
import re
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

STOP = ENGLISH_STOP_WORDS - {"not", "no", "never", "nothing", "but", "very", "too"}
ASPECTS = {"Food": r"food|taste|dish|biryani|chicken", "Service": r"service|staff|waiter",
           "Ambience": r"ambien|decor|atmosphere|music", "Delivery": r"deliver|packag|parcel",
           "Price": r"price|cost|expensive|worth|value"}

def clean_text(t):
    t = re.sub(r"http\S+|www\.\S+", " ", str(t).lower()).replace("n't", " not")
    return " ".join(w for w in re.findall(r"[a-z]+", t) if w not in STOP and len(w) > 1)

def area(link):
    """Area named at the end of the Zomato link; 'Not stated' if absent."""
    if not isinstance(link, str):   # missing or invalid link
        return "Not stated"
    for a in ["gachibowli", "kondapur", "banjara-hills", "jubilee-hills", "hitech-city",
              "madhapur", "financial-district", "kukatpally", "miyapur", "begumpet"]:
        if a in link.lower():
            return a.replace("-", " ").title()
    return "Not stated"

def load(folder="data"):
    r = pd.read_csv(f"{folder}/Zomato_Restaurant_reviews.csv")
    m = pd.read_csv(f"{folder}/Zomato_Restaurant_names_and_Metadata.csv")
    return r, m

def prepare(r, m):
    r = r.drop_duplicates().copy()
    r["Rating"] = pd.to_numeric(r["Rating"], errors="coerce")   # 'Like' becomes NaN
    r = r.dropna(subset=["Rating", "Review"])
    r["Time"] = pd.to_datetime(r["Time"], format="%m/%d/%Y %H:%M", errors="coerce")   # a bad date becomes NaT, the row is kept
    meta = r["Metadata"].fillna("")
    for col, word in [("Reviewer_reviews", "Review"), ("Followers", "Follower")]:
        r[col] = pd.to_numeric(meta.str.extract(rf"([\d,]+) {word}")[0].str.replace(",", ""))   # NaN = not stated, 0 = really zero
    m = m.copy()
    m["Cost"] = pd.to_numeric(m["Cost"].astype(str).str.replace(",", ""), errors="coerce")
    m["Area"] = m["Links"].map(area)
    m["Collections"] = m["Collections"].fillna("None")
    m["Timings"] = m["Timings"].fillna("Not stated")
    d = r.merge(m, left_on="Restaurant", right_on="Name", how="left", validate="many_to_one").drop(columns="Name")
    d["Clean_review"] = d["Review"].map(clean_text)
    d["Words"] = d["Review"].str.split().str.len()
    d["Positive"] = (d["Rating"] >= 4).astype(int)
    for k, p in ASPECTS.items():
        d[k] = d["Review"].str.lower().str.contains(rf"\b(?:{p})", regex=True)
    d["Segment"] = pd.cut(d["Cost"], [0, 600, 1200, 1e9], labels=["Budget", "Mid", "Premium"])
    return d.reset_index(drop=True)

def restaurants(d):
    g = d.groupby("Restaurant").agg(Rating=("Rating", "mean"), Reviews=("Rating", "size"),
        Positive=("Positive", "mean"), Cost=("Cost", "first"), Cuisines=("Cuisines", "first"), Area=("Area", "first"))
    c = g["Rating"].mean()
    g["Score"] = (g.Rating * g.Reviews + c * 20) / (g.Reviews + 20)   # small samples pulled to the mean
    return g.reset_index()

def cuisines(d):
    e = d.assign(Cuisine=d.Cuisines.str.split(", ")).explode("Cuisine")
    return e.groupby("Cuisine").agg(Restaurants=("Restaurant", "nunique"), Reviews=("Rating", "size"), Rating=("Rating", "mean"))

def report_card(d, name):
    """Negative-review share by topic: one restaurant against all reviews."""
    own = d[d.Restaurant == name]
    rows = [(k, int(own[k].sum()), 1 - own[own[k]].Positive.mean(), 1 - d[d[k]].Positive.mean()) for k in ASPECTS]
    t = pd.DataFrame(rows, columns=["Topic", "Mentions", "This restaurant", "All restaurants"]).set_index("Topic")
    t["Gap"] = t["This restaurant"] - t["All restaurants"]
    return t

MAIN = ["North Indian", "Chinese", "Continental", "Biryani", "Fast Food", "Desserts"]

def cluster_features(R):
    """Rating, log cost and main cuisine flags for each restaurant."""
    F = R[["Rating"]].assign(LogCost=np.log(R.Cost))
    for c in MAIN:
        F[c] = R.Cuisines.str.contains(c).astype(int)
    return F

def cluster(R, k=5):
    """K-Means on scaled features; returns named clusters and their profile."""
    F = cluster_features(R)
    lab = KMeans(k, n_init=20, random_state=42).fit_predict(StandardScaler().fit_transform(F))
    prof = F.assign(Cost=R.Cost).groupby(lab).mean()
    names = {i: "Dessert places" if p.Desserts > .5 else "Biryani, North Indian, Chinese" if p.Biryani > .5
             else "Premium, Continental-led" if p.Continental > .5 else "North Indian and Chinese" if p.Chinese > .5
             else "Budget fast food and others" for i, p in prof.iterrows()}
    out = R.assign(Cluster=[names[i] for i in lab])
    prof = prof.rename(index=names)
    prof.insert(0, "Restaurants", out.Cluster.value_counts())
    return out, prof.round(2)
