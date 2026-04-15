import pandas as pd
import numpy as np
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# 1. DATASET
# ─────────────────────────────────────────────
df = pd.read_csv("C:/Users/V Raghul/Desktop/Text/CLASSIFICATION/dataset.txt.txt", sep="|")

print("Initial Data:\n", df.head())

df = pd.DataFrame(data)

# ─────────────────────────────────────────────
# 2. SUSPICIOUS KEYWORDS (Explainable AI)
# ─────────────────────────────────────────────
SUSPICIOUS_KEYWORDS = [
    "bank details", "bank account", "registration fee", "joining fee",
    "security deposit", "pay to join", "instant payout", "no experience required",
    "whatsapp", "bit.ly", "earn.*per month", "work from home.*earn",
    "id proof", "aadhaar copy", "moneygain", "xyz.com", "urgent hiring", "pay.*download"
]

def highlight_suspicious(text):
    found = []
    for kw in SUSPICIOUS_KEYWORDS:
        if re.search(kw, text, re.IGNORECASE):
            found.append(kw.replace(".*", " "))
    return found

# ─────────────────────────────────────────────
# 3. TEXT PREPROCESSING
# ─────────────────────────────────────────────
def preprocess(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', ' url ', text)
    text = re.sub(r'\S+@\S+', ' email ', text)
    text = re.sub(r'\+?\d[\d\s\-]{8,}', ' phone ', text)
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

df['clean_desc'] = df['description'].apply(preprocess)

# ─────────────────────────────────────────────
# 4. FEATURE EXTRACTION — TF-IDF
# ─────────────────────────────────────────────
tfidf = TfidfVectorizer(ngram_range=(1, 2), max_features=500, sublinear_tf=True)
X = tfidf.fit_transform(df['clean_desc'])
y = df['is_fake'].values

# ─────────────────────────────────────────────
# 5. CLASSIFIERS
# ─────────────────────────────────────────────
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42),
    "Naive Bayes":         MultinomialNB(),
    "SVM (Linear)":        SVC(kernel='linear', probability=True, random_state=42)
}

# ─────────────────────────────────────────────
# 6. CROSS-VALIDATION
# ─────────────────────────────────────────────
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

print("=" * 65)
print("   FAKE JOB POSTING DETECTOR")
print("=" * 65)
print(f"\n{'Model':<25} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1-Score':>10}")
print("-" * 65)

results = {}
for name, clf in models.items():
    acc  = cross_val_score(clf, X, y, cv=cv, scoring='accuracy').mean()
    prec = cross_val_score(clf, X, y, cv=cv, scoring='precision').mean()
    rec  = cross_val_score(clf, X, y, cv=cv, scoring='recall').mean()
    f1   = cross_val_score(clf, X, y, cv=cv, scoring='f1').mean()
    results[name] = {"Accuracy": acc, "Precision": prec, "Recall": rec, "F1-Score": f1}
    print(f"{name:<25} {acc:>10.4f} {prec:>10.4f} {rec:>10.4f} {f1:>10.4f}")

# ─────────────────────────────────────────────
# 7. BEST MODEL — FULL TRAINING + REPORT
# ─────────────────────────────────────────────
best_name = max(results, key=lambda n: results[n]["F1-Score"])
best_clf  = models[best_name]
best_clf.fit(X, y)
y_pred = best_clf.predict(X)

print(f"\n✅ Best Model : {best_name}")
print(f"\nClassification Report:\n{classification_report(y, y_pred, target_names=['Real','Fake'])}")
print(f"Confusion Matrix:\n{confusion_matrix(y, y_pred)}")

# ─────────────────────────────────────────────
# 8. PER-POSTING PREDICTIONS + EXPLAINABILITY
# ─────────────────────────────────────────────
df['predicted']        = best_clf.predict(X)
df['confidence']       = best_clf.predict_proba(X).max(axis=1)
df['suspicious_words'] = df['description'].apply(highlight_suspicious)
df['correct']          = df['predicted'] == df['is_fake']

print("\n" + "=" * 95)
print("   PER-POSTING PREDICTIONS WITH SUSPICIOUS KEYWORD HIGHLIGHTS")
print("=" * 95)
print(f"{'ID':<3} {'Title':<30} {'Actual':>6} {'Pred':>6} {'Conf':>5}  {'OK':>2}  Suspicious Keywords")
print("-" * 95)

for _, row in df.iterrows():
    actual = "FAKE" if row['is_fake']    else "REAL"
    pred   = "FAKE" if row['predicted']  else "REAL"
    mark   = "✓"   if row['correct']    else "✗"
    sw     = ", ".join(row['suspicious_words'][:3]) if row['suspicious_words'] else "None"
    print(f"{int(row['id']):<3} {row['title']:<30} {actual:>6} {pred:>6} {row['confidence']:>5.2f}  {mark}   {sw}")

# ─────────────────────────────────────────────
# 9. TEST WITH YOUR OWN CUSTOM JOB POSTING
# ─────────────────────────────────────────────
print("\n" + "=" * 65)
print("   TEST YOUR OWN JOB POSTING")
print("=" * 65)

def predict_job(description):
    cleaned   = preprocess(description)
    features  = tfidf.transform([cleaned])
    verdict   = best_clf.predict(features)[0]
    confidence= best_clf.predict_proba(features).max()
    sus_words = highlight_suspicious(description)

    print(f"\nInput     : {description[:80]}...")
    print(f"Verdict   : {'🚨 FAKE' if verdict == 1 else '✅ REAL'}")
    print(f"Confidence: {confidence:.2%}")
    print(f"Suspicious: {', '.join(sus_words) if sus_words else 'None detected'}")

# --- Example custom tests ---
predict_job("Earn 90,000 per month from home! No experience needed. Pay 500 registration fee to start. WhatsApp us now.")
predict_job("We are hiring a Python Developer with 3+ years of Django experience. Salary: 9-12 LPA. Apply at careers@techfirm.in.")
predict_job("Data Science Intern needed. Must know Python and basic ML. Stipend 8000/month. Apply at hr@ailab.in.")