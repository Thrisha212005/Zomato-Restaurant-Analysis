# Zomato Restaurant Analysis: Hyderabad Case Study

## Run
    pip install -r requirements.txt
    jupyter notebook Zomato_Analysis.ipynb   # creates sentiment_model.joblib
    streamlit run app.py
    python -m pytest

## Findings (9,954 reviews, 100 restaurants)
- 38% of ratings are 5 stars, 17% are 1 star.
- Cuisine supply: North Indian is served by 60 restaurants, Chinese by 41. This is not customer demand.
- Average rating: Budget 3.38, Mid 3.64, Premium 3.97. Price segments differ (Kruskal-Wallis).
- Delivery keywords, within restaurant: 3.44 with, 3.56 without (p = 0.26, not significant).
- Longer average reviews go with higher restaurant ratings (Spearman 0.28, p = 0.0055).

## Restaurant clustering (K-Means, k = 5)
| Cluster | Restaurants | Avg rating | Avg cost |
|---|---|---|---|
| Premium, Continental-led | 26 | 4.02 | 1415 |
| North Indian and Chinese | 32 | 3.42 | 848 |
| Biryani, North Indian, Chinese | 14 | 3.41 | 664 |
| Dessert places | 13 | 3.69 | 569 |
| Budget fast food and others | 15 | 3.36 | 437 |

k from 2 to 12 was compared on silhouette, inertia, cluster size and interpretability. Silhouette at k = 5 is 0.29, so groups overlap.

## Classification: rating-defined negative reviews (rating below 4)
Tested on restaurants not used in training.

| Model | CV F1 | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression (used) | 0.844 | 0.873 | 0.884 | 0.878 | 0.966 |
| Naive Bayes | 0.834 | 0.905 | 0.818 | 0.860 | 0.956 |
| Linear SVM | 0.844 | 0.870 | 0.880 | 0.875 | 0.966 |

Logistic Regression and Linear SVM are practically tied. Logistic Regression is used because it gives probabilities and interpretable word coefficients. Scores are from scikit-learn 1.6.1.
Exact duplicate records are removed during cleaning; distinct reviews with the same cleaned text are kept.

## Follow-up cost (estimates assuming 200 reviews a day and 5 minutes per follow-up)
| Threshold | Follow-ups per 100 | False alarms per 100 | Follow-ups per day | Staff hours per day |
|---|---|---|---|---|
| 0.3 | 44.4 | 11.2 | 88.8 | 7.4 |
| 0.5 | 35.5 | 4.5 | 71.0 | 5.9 |
| 0.7 | 28.9 | 1.7 | 57.9 | 4.8 |

## Limitations
Hyderabad-focused (almost all Gachibowli); historical reviews, mostly 2018-2019; topics found by keywords; online-delivery availability is not verified; labels come from ratings, not human sentiment labels; associations are not causes.

## Dashboard
![Overview](screenshots/tab1.png)
![Cuisine and cost](screenshots/tab2.png)
![Reviews](screenshots/tab3.png)
![Predict](screenshots/tab4.png)
![Report card](screenshots/tab5.png)
![Clusters](screenshots/tab6.png)
