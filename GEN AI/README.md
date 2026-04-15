# AI Study Assistant -- Subject-wise Generative AI System

## Overview

The **AI Study Assistant** is a Natural Language Processing (NLP) based
system designed to help students understand academic content more
efficiently. The system processes textbook material and automatically
generates learning resources such as summaries, notes, MCQs,
explanations, and answers to questions.

The project focuses on transforming complex textbook content into
**structured and student-friendly study material** using lightweight NLP
techniques that can run **offline without large AI models or external
APIs**.

------------------------------------------------------------------------

## Features

### 1. Question Answering

Answers student questions based on textbook content using keyword
matching and sentence ranking.

### 2. Automatic Summarization

Generates short summaries of topic content using TF‑IDF sentence scoring
and positional weighting.

### 3. MCQ Generator

Automatically creates multiple-choice questions from textbook content
using regex-based fact extraction.

### 4. Simple Concept Explainer

Simplifies complex explanations using plain language and analogy-based
explanations.

### 5. Study Notes Generator

Extracts the most important sentences from the text to create structured
bullet‑point notes.

------------------------------------------------------------------------

## Subjects Covered

The assistant currently supports four academic subjects:

-   Physics
-   Chemistry
-   Biology
-   Mathematics

Example topics include: - Newton's Laws of Motion - Thermodynamics -
Periodic Table - Chemical Bonding - Cell Structure - Photosynthesis -
Differentiation - Statistics

------------------------------------------------------------------------

## System Architecture

The system consists of three layers:

1.  **Data Layer**
    -   Stores subject content and topic text.
2.  **NLP Processing Layer**
    -   Handles text preprocessing and NLP features.
3.  **Presentation Layer**
    -   Displays summaries, answers, MCQs, and study notes.

------------------------------------------------------------------------

## Text Processing Pipeline

The system processes educational text using the following steps:

1.  Tokenization\
2.  Stopword removal\
3.  Sentence segmentation\
4.  TF‑IDF keyword extraction\
5.  Sentence scoring and ranking

------------------------------------------------------------------------

## Technologies Used

-   Python 3
-   Natural Language Processing (NLP)
-   TF‑IDF Vectorization
-   Regex-based text processing
-   Scikit‑learn

------------------------------------------------------------------------

## Project Workflow

1.  Load textbook topic content\
2.  Preprocess and clean the text\
3.  Extract keywords using TF‑IDF\
4.  Generate summaries, answers, MCQs, explanations, and notes\
5.  Present the results to the user

------------------------------------------------------------------------

## Results

The system achieved the following evaluation performance:

-   **Question Answering Accuracy:** 80%\
-   **MCQ Generation Correctness:** 86%\
-   **Study Notes Relevance:** 95%

These results demonstrate that lightweight NLP techniques can
effectively support self‑directed learning.

------------------------------------------------------------------------

## Future Improvements

Future enhancements may include:

-   Integrating **BERT-based question answering**
-   Extracting textbook content automatically from PDFs
-   Developing a **web interface using Flask or Streamlit**
-   Adding adaptive quizzes and learning analytics
-   Supporting additional subjects

------------------------------------------------------------------------

## Contributors

-   Akash D\
-   Raghul V\
-   Madeshwaran TM\
-   Bharath Raj M

SCOPE\
VIT University, Vellore, India
