# 📰 Fake News Detection using BERT (NLP + Deep Learning)

## 📌 Overview
This project focuses on detecting **fake news using BERT (Bidirectional Encoder Representations from Transformers)** and compares its performance with a traditional **TF-IDF + Logistic Regression** baseline.

The system uses advanced NLP techniques and statistical testing to prove that transformer-based models significantly outperform classical methods.

---

## 🚀 Features
- 🧠 BERT-based deep learning model (fine-tuned)
- 📊 TF-IDF + Logistic Regression baseline comparison
- 🔁 5-Fold Cross Validation
- 📈 Evaluation metrics:
  - Accuracy
  - Precision
  - Recall
  - F1-Score
  - ROC-AUC
- 📉 Statistical Significance Testing:
  - Paired t-test
  - Wilcoxon Signed-Rank Test
- 📊 10 visualization outputs (graphs & plots)

---

## 🗂️ Dataset
- 📚 Dataset: **WELFake Dataset**
- Total Articles: **72,134**
- Used Subset: **3,000 articles**
- Classes:
  - Real News
  - Fake News
- Features:
  - Title
  - Text
  - Label (0 = Fake, 1 = Real)

---

## ⚙️ Methodology

### 1. Preprocessing
- Merge title + text
- Remove short/empty entries
- Encode labels (0/1)
- Train-test split (80:20)

---

### 2. Baseline Model
- TF-IDF Vectorizer
  - Max features: 10,000
  - Unigrams + Bigrams
- Logistic Regression
  - Max iterations: 1000
  - Balanced class weights

---

### 3. BERT Model
- Model: `bert-base-uncased`
- Key Settings:
  - Max token length: 128
  - Batch size: 16
  - Epochs: 3
  - Learning rate: 2e-5
  - Dropout: 0.3
- Optimizer: AdamW
- Gradient clipping applied

---

### 4. Statistical Testing
- 5-Fold Stratified Cross Validation
- Tests used:
  - Paired t-test
  - Wilcoxon Signed-Rank Test
- Significance level: **p < 0.05**

---

## 📊 Results

| Model              | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|-------------------|---------|----------|--------|----------|---------|
| TF-IDF + LR       | ~0.91   | ~0.91    | ~0.90  | ~0.91    | ~0.96   |
| BERT (Fine-tuned) | ~0.95   | ~0.95    | ~0.95  | ~0.95    | ~0.99   |

✅ **Best Model: BERT**

---

## 📈 Visualizations Generated
- Class distribution
- Text length analysis
- Training history
- Confusion matrix
- ROC curve comparison
- Metric comparison chart
- Cross-validation performance
- Statistical test results
- Confidence distribution
- Final summary table

---

## 🔍 Key Insights
- BERT captures **contextual meaning** better than TF-IDF
- Higher **recall** → fewer fake news missed
- ROC-AUC (~0.99) shows strong classification ability
- Statistical tests confirm improvements are **significant**

---

## 🔄 Workflow

1. Input news text
2. Preprocess data
3. Apply TF-IDF / BERT
4. Train models
5. Evaluate performance
6. Perform statistical testing
7. Generate visualizations

---

## 🛠️ Technologies Used
- Python 3
- Transformers (HuggingFace)
- PyTorch
- scikit-learn
- pandas, numpy
- matplotlib

---

## 📌 Future Work
- Train on full dataset (72K articles)
- Use GPU for better performance
- Try advanced models:
  - RoBERTa
  - DistilBERT
- Add multimodal detection (text + images)
- Deploy as web application/API

---

## 📚 References
- BERT (Devlin et al., 2019)
- WELFake Dataset (IEEE)
- FakeBERT & other NLP research papers

---

## 👨‍💻 Author
**Akash D**  
Computer Science Student  

---

## ⭐ Conclusion
This project proves that **BERT-based models significantly outperform traditional NLP techniques** in fake news detection, supported by strong evaluation metrics and statistical validation.
