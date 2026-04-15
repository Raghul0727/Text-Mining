# Mental Health Tweet Clustering using NLP and Unsupervised Learning

## Overview

This project analyzes social media tweets related to mental health using
Natural Language Processing (NLP) and unsupervised machine learning
techniques. The goal is to group tweets into emotional categories such
as **Anxiety, Depression, Motivation, and Neutral**.

By clustering tweets based on their textual content, the system
demonstrates how social media data can be used for emotional pattern
analysis and early mental health signal detection.

------------------------------------------------------------------------

## Project Features

-   Text preprocessing for cleaning tweet data
-   Feature extraction using **TF-IDF with unigrams and bigrams**
-   Implementation of multiple clustering algorithms
-   Evaluation using clustering performance metrics
-   Identification of emotional categories from tweet text
-   Keyword-based cluster interpretation

------------------------------------------------------------------------

## Dataset

The dataset contains **20 curated tweets** representing four emotional
categories:

-   Anxiety
-   Depression
-   Motivation
-   Neutral

Each category contains **5 tweets**, creating a balanced dataset for
clustering analysis.

------------------------------------------------------------------------

## Methodology

### 1. Text Preprocessing

Tweets are cleaned using the following steps: - Convert text to
lowercase - Remove punctuation and special characters - Normalize
whitespace

### 2. Feature Extraction

The system uses **TF-IDF Vectorization** with: - Unigrams and bigrams -
Maximum 300 features - Sublinear term frequency scaling

### 3. Clustering Algorithms

Three clustering algorithms are used:

-   **K-Means Clustering**
-   **Agglomerative Clustering (Ward Linkage)**
-   **Agglomerative Clustering (Complete Linkage)**

Each algorithm groups tweets into **four clusters** corresponding to the
emotional categories.

------------------------------------------------------------------------

## Evaluation Metrics

The clustering performance is evaluated using:

-   Silhouette Score
-   Davies-Bouldin Index
-   Adjusted Rand Index (ARI)
-   Normalized Mutual Information (NMI)
-   V-Measure
-   Cluster Purity

------------------------------------------------------------------------

## Results

Among the tested algorithms, **Agglomerative Clustering with Ward
Linkage** achieved the best performance.

Key results:

-   Silhouette Score: **0.0345**
-   Adjusted Rand Index (ARI): **0.5983**
-   V-Measure: **0.7585**
-   Overall Cluster Purity: **85%**

These results show that hierarchical clustering methods perform better
than traditional K-Means for short text clustering.

------------------------------------------------------------------------

## Technologies Used

-   Python 3
-   Natural Language Processing (NLP)
-   Scikit-learn
-   TF-IDF Vectorization
-   Unsupervised Machine Learning

------------------------------------------------------------------------

## Project Workflow

1.  Input tweet text
2.  Preprocess and clean the text
3.  Convert text into TF-IDF feature vectors
4.  Apply clustering algorithms
5.  Map clusters to emotional categories
6.  Evaluate clustering performance
7.  Generate cluster keyword summaries

------------------------------------------------------------------------

## Future Improvements

Possible improvements include:

-   Expanding the dataset to **1000+ tweets**
-   Using **BERT or Sentence-BERT embeddings**
-   Implementing **density-based clustering (HDBSCAN)**
-   Building a real-time mental health monitoring dashboard

------------------------------------------------------------------------

## Contributors

-   Akash D
-   Raghul V
-   Madeshwaran TM
-   Bharath Raj M

SCOPE\
VIT University, Vellore, India
