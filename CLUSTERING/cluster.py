import pandas as pd
import numpy as np
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import (silhouette_score, davies_bouldin_score,
                             adjusted_rand_score, normalized_mutual_info_score,
                             homogeneity_score, completeness_score, v_measure_score)
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# 1. DATASET
# ─────────────────────────────────────────────
df = pd.read_csv("C:/Users/V Raghul/Desktop/Text/CLUSTERING/dataset.txt", sep="|")

print("Initial Data:\n", df.head())

df = pd.DataFrame(data)

# ─────────────────────────────────────────────
# 2. PREPROCESSING
# ─────────────────────────────────────────────
def preprocess(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s']", " ", text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

df['clean'] = df['text'].apply(preprocess)

# ─────────────────────────────────────────────
# 3. TF-IDF FEATURE EXTRACTION
# ─────────────────────────────────────────────
tfidf = TfidfVectorizer(ngram_range=(1, 2), max_features=300, sublinear_tf=True)
X = tfidf.fit_transform(df['clean'])
X_dense = X.toarray()

# Encode ground truth
le = LabelEncoder()
y_true = le.fit_transform(df['cluster_label'])

# ─────────────────────────────────────────────
# 4. CLUSTERING ALGORITHMS
# ─────────────────────────────────────────────
algorithms = {
    "K-Means (k=4)":           KMeans(n_clusters=4, random_state=42, n_init=20),
    "Agglomerative (Ward)":    AgglomerativeClustering(n_clusters=4, linkage='ward'),
    "Agglomerative (Complete)":AgglomerativeClustering(n_clusters=4, linkage='complete'),
}

print("=" * 75)
print("   MENTAL HEALTH TWEET CLUSTERING")
print("=" * 75)
print(f"\n{'Algorithm':<28} {'Silhouette':>10} {'DB-Index':>10} {'ARI':>8} {'NMI':>8} {'V-Measure':>10}")
print("-" * 74)

results = {}
for name, algo in algorithms.items():
    labels = algo.fit_predict(X_dense)
    sil = silhouette_score(X_dense, labels)
    db  = davies_bouldin_score(X_dense, labels)
    ari = adjusted_rand_score(y_true, labels)
    nmi = normalized_mutual_info_score(y_true, labels)
    vm  = v_measure_score(y_true, labels)
    results[name] = {"labels": labels, "Silhouette": sil, "DB": db, "ARI": ari, "NMI": nmi, "VM": vm}
    print(f"{name:<28} {sil:>10.4f} {db:>10.4f} {ari:>8.4f} {nmi:>8.4f} {vm:>10.4f}")

# ─────────────────────────────────────────────
# 5. BEST MODEL — MAP CLUSTERS
# ─────────────────────────────────────────────
best_name   = max(results, key=lambda n: results[n]["Silhouette"])
best_labels = results[best_name]["labels"]

# Map each cluster → dominant ground-truth label
label_names = le.classes_
cluster_map = {}
for c in range(4):
    idxs = [i for i, l in enumerate(best_labels) if l == c]
    dominant = pd.Series(y_true[idxs]).mode()[0]
    cluster_map[c] = label_names[dominant]

df['predicted_cluster'] = best_labels
df['predicted_label']   = [cluster_map[l] for l in best_labels]
df['correct']           = df['predicted_label'] == df['cluster_label']

print(f"\n✅ Best Algorithm : {best_name}")
print(f"   Cluster Map   : {cluster_map}")

# ─────────────────────────────────────────────
# 6. PER-TWEET RESULTS
# ─────────────────────────────────────────────
print(f"\n{'ID':<3} {'Tweet (55 chars)':<57} {'Actual':>12} {'Predicted':>12} {'OK':>4}")
print("-" * 92)
for _, row in df.iterrows():
    txt  = row['text'][:53] + ".."
    mark = "✓" if row['correct'] else "✗"
    print(f"{int(row['id']):<3} {txt:<57} {row['cluster_label']:>12} {row['predicted_label']:>12}  {mark}")

# ─────────────────────────────────────────────
# 7. CLUSTER SUMMARY
# ─────────────────────────────────────────────
print(f"\n{'Cluster':>8} {'Label':>14} {'Total':>8} {'Correct':>10} {'Purity':>8}")
print("-" * 50)
for c in range(4):
    mask  = df['predicted_cluster'] == c
    total = mask.sum()
    corr  = df[mask]['correct'].sum()
    print(f"{c:>8} {cluster_map[c]:>14} {total:>8} {corr:>10} {corr/total:>8.1%}")

print(f"\nOverall Purity : {df['correct'].mean():.2%}")

# ─────────────────────────────────────────────
# 8. TEST YOUR OWN TWEET
# ─────────────────────────────────────────────
print("\n" + "=" * 65)
print("   TEST YOUR OWN TWEET")
print("=" * 65)

def predict_tweet(tweet_text):
    cleaned  = preprocess(tweet_text)
    features = tfidf.transform([cleaned]).toarray()
    # Find nearest cluster centroid
    from sklearn.cluster import KMeans as KM
    km = KM(n_clusters=4, random_state=42, n_init=20)
    km.fit(X_dense)
    cluster_num = km.predict(features)[0]
    label = cluster_map.get(cluster_num, "Unknown")
    print(f"\nTweet     : {tweet_text[:80]}")
    print(f"Cluster   : {cluster_num}  →  {label}")

# Example custom tests
predict_tweet("I feel like the world is closing in and I can't breathe. So scared all the time.")
predict_tweet("Nothing motivates me anymore. I've stopped replying to messages. I feel invisible.")
predict_tweet("I woke up, made breakfast, and went for a short walk. Pretty standard Tuesday.")
predict_tweet("Set three new goals today! Ready to crush it and keep improving every day!")