# 🛡️ Fake Job Posting Detector (NLP + Machine Learning)

## 📌 Overview
This project presents a **Fake Job Posting Detector** using **Text Mining and Natural Language Processing (NLP)** techniques. It classifies job postings as **Real or Fake** using machine learning models and highlights suspicious keywords for explainability.

Fraudulent job postings often include unrealistic salaries, request payments, or ask for sensitive data. This system helps identify such scams automatically.

---

## 🚀 Features
- 🔍 Text preprocessing (cleaning, normalization)
- 📊 TF-IDF vectorization with **unigrams + bigrams**
- 🤖 Multiple ML models:
  - Logistic Regression
  - Random Forest
  - Naïve Bayes
  - Support Vector Machine (SVM)
- 📈 5-Fold Stratified Cross Validation
- 🧠 Explainable AI (XAI) with keyword highlighting
- ✅ Real/Fake prediction with confidence score

---

## 🗂️ Dataset
- Total Records: **20 job postings**
- Real Jobs: **11**
- Fake Jobs: **9**
- Features:
  - Job Title
  - Description
  - Company Name
  - Location
  - Email
  - Label (Real/Fake)

---

## ⚙️ Methodology

### 1. Text Preprocessing
- Lowercasing
- URL → `url`
- Email → `email`
- Phone → `phone`
- Remove special characters

### 2. Feature Extraction
- TF-IDF Vectorizer
- `ngram_range = (1,2)` (Unigrams + Bigrams)
- Max features: 500

### 3. Models Used
- Logistic Regression
- Random Forest
- Naïve Bayes
- SVM (Linear)

### 4. Evaluation Metrics
- Accuracy
- Precision
- Recall
- F1-Score

---

## 📊 Results

| Model                | Accuracy | Precision | Recall | F1 Score |
|---------------------|---------|----------|--------|----------|
| Logistic Regression | 95%     | 1.00     | 0.90   | 0.93     |
| Random Forest       | 90%     | 0.90     | 0.90   | 0.90     |
| Naïve Bayes         | 90%     | 0.90     | 0.90   | 0.90     |
| SVM                 | 90%     | 0.90     | 0.90   | 0.90     |

✅ Best Model: **Logistic Regression**

---

## ⚠️ Fraud Indicators Detected
The system flags suspicious keywords such as:
- Bank details
- Registration fee / Joining fee
- No experience + High salary
- WhatsApp-only contact
- Aadhaar request
- Instant payout offers

---

## 🔄 Workflow

1. Input job description
2. Preprocess text
3. Apply TF-IDF vectorization
4. Predict using trained model
5. Highlight suspicious keywords
6. Output result (Real / Fake)

---

## 🛠️ Technologies Used
- Python 3
- scikit-learn
- pandas, numpy
- NLP techniques (TF-IDF)
- Regex (for keyword detection)

---

## 📌 Future Enhancements
- Use larger datasets (EMSCAD / Kaggle)
- Apply BERT / Deep Learning models
- Handle class imbalance using SMOTE
- Deploy as Web App / API / Browser Extension

---

## 📚 References
- Federal Trade Commission (FTC) – Job Scams
- IEEE & IJERT Research Papers on Fake Job Detection
- NLP & Machine Learning studies

---

## 👨‍💻 Author
**Akash D**  
Computer Science Student  

---

## ⭐ Conclusion
This project demonstrates how **NLP + Machine Learning** can effectively detect fraudulent job postings with high accuracy while maintaining explainability.
