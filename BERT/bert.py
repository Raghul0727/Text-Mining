# ============================================================
# FAKE NEWS DETECTION — BERT (GPU OPTIMIZED)
# Includes: Baseline, BERT, Evaluation, Plots, ZIP Export
# ============================================================

# -------------------- INSTALL --------------------
!pip install -q transformers

# -------------------- IMPORTS --------------------
import os, time, random, warnings, shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import *
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertForSequenceClassification
from torch.cuda.amp import autocast, GradScaler

warnings.filterwarnings('ignore')

# -------------------- CONFIGURATION --------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using Device:", DEVICE)

# Dataset path (Kaggle)
CSV_PATH = "/kaggle/input/welfake-dataset/WELFake_Dataset.csv"

# Output directory
FIGURES_DIR = "/kaggle/working/figures"
os.makedirs(FIGURES_DIR, exist_ok=True)

# Hyperparameters
N_SAMPLES = 3000
MAX_LEN = 128
BATCH_SIZE = 16
EPOCHS = 3
LR = 2e-5

torch.backends.cudnn.benchmark = True

# ============================================================
# 1. LOAD AND PREPROCESS DATA
# ============================================================

df = pd.read_csv(CSV_PATH)

# Combine title and text
df['combined_text'] = df['title'].fillna('') + " " + df['text'].fillna('')
df = df[df['combined_text'].str.len() > 10]

# Sample dataset (for faster training)
df_sample, _ = train_test_split(
    df[['combined_text', 'label']],
    train_size=N_SAMPLES,
    stratify=df['label'],
    random_state=SEED
)

texts = df_sample['combined_text'].tolist()
labels = df_sample['label'].tolist()

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    texts, labels, test_size=0.2, stratify=labels, random_state=SEED
)

# ============================================================
# 2. BASELINE MODEL (TF-IDF + LOGISTIC REGRESSION)
# ============================================================

tfidf = TfidfVectorizer(max_features=10000)
X_tr = tfidf.fit_transform(X_train)
X_te = tfidf.transform(X_test)

baseline_model = LogisticRegression(max_iter=1000)
baseline_model.fit(X_tr, y_train)

baseline_preds = baseline_model.predict(X_te)
baseline_proba = baseline_model.predict_proba(X_te)[:, 1]

print("\nBaseline Performance:")
print("Accuracy:", accuracy_score(y_test, baseline_preds))

# ============================================================
# 3. BERT DATASET AND LOADER
# ============================================================

tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

class NewsDataset(Dataset):
    def __init__(self, texts, labels):
        self.texts = texts
        self.labels = labels

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = tokenizer(
            self.texts[idx],
            max_length=MAX_LEN,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        return {
            'input_ids': enc['input_ids'].squeeze(0),
            'attention_mask': enc['attention_mask'].squeeze(0),
            'label': torch.tensor(self.labels[idx])
        }

def create_loader(texts, labels, shuffle=True):
    return DataLoader(
        NewsDataset(texts, labels),
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=2,
        pin_memory=True
    )

# ============================================================
# 4. BERT TRAINING FUNCTION (GPU + MIXED PRECISION)
# ============================================================

def train_bert(X_tr, y_tr):
    model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=2)
    model.to(DEVICE)

    loader = create_loader(X_tr, y_tr)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    scaler = GradScaler()

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0

        for batch in loader:
            optimizer.zero_grad()

            ids = batch['input_ids'].to(DEVICE, non_blocking=True)
            mask = batch['attention_mask'].to(DEVICE, non_blocking=True)
            labels = batch['label'].to(DEVICE, non_blocking=True)

            with autocast():
                outputs = model(input_ids=ids, attention_mask=mask, labels=labels)
                loss = outputs.loss

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()

        print(f"Epoch {epoch+1}/{EPOCHS} Loss: {total_loss/len(loader):.4f}")

    return model

# ============================================================
# 5. TRAIN MODEL
# ============================================================

start_time = time.time()
bert_model = train_bert(X_train, y_train)

# ============================================================
# 6. EVALUATION
# ============================================================

def evaluate(model, texts, labels):
    loader = create_loader(texts, labels, False)
    model.eval()

    preds, probs = [], []

    with torch.no_grad():
        for batch in loader:
            ids = batch['input_ids'].to(DEVICE)
            mask = batch['attention_mask'].to(DEVICE)

            outputs = model(input_ids=ids, attention_mask=mask)
            prob = torch.softmax(outputs.logits, dim=1).cpu().numpy()

            preds.extend(np.argmax(prob, axis=1))
            probs.extend(prob[:, 1])

    return np.array(preds), np.array(probs)

bert_preds, bert_probs = evaluate(bert_model, X_test, y_test)

print("\nBERT Performance:")
print("Accuracy:", accuracy_score(y_test, bert_preds))
print("F1 Score:", f1_score(y_test, bert_preds))
print("ROC AUC:", roc_auc_score(y_test, bert_probs))

# ============================================================
# 7. PLOTS (SAVED)
# ============================================================

# Confusion Matrix
cm = confusion_matrix(y_test, bert_preds)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix")
plt.savefig(f"{FIGURES_DIR}/confusion_matrix.png")
plt.close()

# ROC Curve
fpr, tpr, _ = roc_curve(y_test, bert_probs)
plt.figure()
plt.plot(fpr, tpr)
plt.plot([0,1],[0,1],'--')
plt.title("ROC Curve")
plt.savefig(f"{FIGURES_DIR}/roc_curve.png")
plt.close()

# Metric Comparison
metrics = {
    "Accuracy": accuracy_score(y_test, bert_preds),
    "F1": f1_score(y_test, bert_preds),
    "Precision": precision_score(y_test, bert_preds),
    "Recall": recall_score(y_test, bert_preds)
}
plt.figure()
plt.bar(metrics.keys(), metrics.values())
plt.title("Performance Metrics")
plt.savefig(f"{FIGURES_DIR}/metrics.png")
plt.close()

print("\nPlots saved successfully.")

# ============================================================
# 8. ZIP OUTPUT FILES
# ============================================================

shutil.make_archive('/kaggle/working/figures_zip', 'zip', FIGURES_DIR)
print("\nZIP file created: /kaggle/working/figures_zip.zip")

# ============================================================
# FINAL SUMMARY
# ============================================================

print("\nTotal Runtime:", (time.time() - start_time)/60, "minutes")
print("Execution Completed Successfully.")