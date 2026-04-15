"""
============================================================
  AI Study Assistant — Generative AI Text Mining Project
============================================================
  Features:
    1. Ask questions  → AI answers from subject content
    2. Get summaries  → Auto-summarize topic paragraphs
    3. Auto-generate MCQs → Quiz questions with 4 options
    4. Explain simply → ELI15 concept explanations
    5. Generate notes → Bullet-point study notes

  Dataset: Textbook/notes text (PDF → extracted text)
           Simulated inline for this project.

  Techniques:
    - TF-IDF based keyword extraction
    - Text chunking & sentence scoring
    - Template-based MCQ generation
    - NLP: tokenization, stopword removal, frequency scoring
============================================================
"""

import re
import math
import random
from collections import defaultdict, Counter

# ─────────────────────────────────────────────────────────────
# SECTION 1: DATASET — Textbook Content (PDF → Text)
# ─────────────────────────────────────────────────────────────

SUBJECTS = {
    "Physics": {
        "Newton's Laws of Motion": """
Newton's Laws of Motion are three fundamental principles that form the foundation of classical mechanics. 
They were formulated by Sir Isaac Newton in 1687 in his work Philosophiae Naturalis Principia Mathematica.

The First Law of Motion, also known as the Law of Inertia, states that an object at rest stays at rest, 
and an object in motion stays in motion with the same speed and in the same direction unless acted upon 
by an unbalanced external force. Inertia is the tendency of an object to resist changes in its state of motion. 
The greater the mass of an object, the greater its inertia.

The Second Law of Motion states that the acceleration of an object is directly proportional to the net force 
acting on it and inversely proportional to its mass. This is expressed mathematically as F = ma, where F is 
the net force in Newtons, m is the mass in kilograms, and a is the acceleration in metres per second squared. 
If the net force on an object doubles, its acceleration doubles. If the mass doubles, the acceleration halves.

The Third Law of Motion states that for every action there is an equal and opposite reaction. When object A 
exerts a force on object B, then object B exerts an equal force in the opposite direction on object A. 
Examples include a rocket expelling gas downward to move upward, and a swimmer pushing water backward to 
move forward. Action and reaction forces always act on different objects and never cancel each other out.

Newton's laws have wide applications including vehicle dynamics, spacecraft trajectory calculations, 
structural engineering, and sports biomechanics. They are valid for objects moving at speeds much less 
than the speed of light and form the basis of classical mechanics.
""",
        "Thermodynamics": """
Thermodynamics is the branch of physics that deals with heat, work, temperature, and their relationship 
to energy and entropy. The field was developed during the nineteenth century to explain steam engines 
and has since become fundamental to all of science and engineering.

The Zeroth Law of Thermodynamics states that if two systems are each in thermal equilibrium with a third 
system, they are in thermal equilibrium with each other. This law establishes the concept of temperature.

The First Law of Thermodynamics is the law of conservation of energy. It states that energy cannot be 
created or destroyed, only converted from one form to another. For a thermodynamic system, the change 
in internal energy equals the heat added to the system minus the work done by the system: ΔU = Q - W.

The Second Law of Thermodynamics states that the total entropy of an isolated system can never decrease 
over time. Entropy is a measure of the disorder or randomness of a system. Heat flows spontaneously from 
a hotter object to a cooler one, never the reverse. This law explains why engines cannot be 100% efficient.

The Third Law of Thermodynamics states that as the temperature of a system approaches absolute zero 
(0 Kelvin or -273.15°C), the entropy of the system approaches a minimum constant value.

Applications of thermodynamics include heat engines, refrigerators, air conditioners, power plants, 
chemical reactions, and biological metabolism.
"""
    },
    "Chemistry": {
        "Periodic Table": """
The Periodic Table is a systematic arrangement of all known chemical elements organized by increasing 
atomic number and grouped by similar chemical properties. It was developed by Dmitri Mendeleev in 1869 
and has been expanded as new elements were discovered.

Elements in the periodic table are arranged in 18 vertical columns called groups and 7 horizontal rows 
called periods. Elements in the same group have the same number of valence electrons and therefore exhibit 
similar chemical properties. For example, Group 1 elements (alkali metals) all react vigorously with water.

The periodic table is divided into metals, nonmetals, and metalloids. Metals occupy the left and center 
of the table, nonmetals are on the right, and metalloids form a diagonal border between them. Metals are 
generally shiny, malleable, and good conductors of heat and electricity.

Atomic number represents the number of protons in the nucleus of an atom and uniquely identifies each element. 
Atomic mass represents the average mass of an atom of an element, taking into account all its isotopes.

The periods of the table correspond to the number of electron shells. Period 1 has 2 elements (H and He), 
Period 2 has 8 elements, Period 3 has 8 elements, and Periods 4 and 5 have 18 elements each.

Key groups include: Group 1 (Alkali Metals: Li, Na, K), Group 2 (Alkaline Earth Metals: Mg, Ca), 
Group 17 (Halogens: F, Cl, Br, I), and Group 18 (Noble Gases: He, Ne, Ar, Kr).
""",
        "Chemical Bonding": """
Chemical bonding refers to the attractive forces that hold atoms together in compounds. The main types 
of chemical bonds are ionic bonds, covalent bonds, and metallic bonds.

Ionic bonds form between atoms with large differences in electronegativity, typically between metals and 
nonmetals. In ionic bonding, electrons are transferred from the metal atom to the nonmetal atom, creating 
positively charged ions (cations) and negatively charged ions (anions). The electrostatic attraction 
between opposite charges holds the compound together. Sodium chloride (NaCl) is a classic example.

Covalent bonds form between nonmetal atoms that share electrons. In a single covalent bond, one pair of 
electrons is shared. In double bonds, two pairs are shared, and in triple bonds, three pairs are shared. 
The shared electrons are attracted to both nuclei, holding the atoms together. Water (H2O) and carbon 
dioxide (CO2) are covalent compounds.

Metallic bonds exist in metals, where valence electrons are delocalized and form a sea of electrons 
surrounding positively charged metal ions. This explains why metals conduct electricity and heat well.

Hydrogen bonds are weak intermolecular forces that occur when hydrogen is bonded to a highly 
electronegative atom (N, O, or F) and is attracted to another electronegative atom. Hydrogen bonding 
gives water its unusually high boiling point and surface tension.
"""
    },
    "Biology": {
        "Cell Structure": """
The cell is the basic structural and functional unit of all living organisms. All living things are made 
of one or more cells, all cells come from pre-existing cells, and all vital functions of an organism 
occur within cells.

Prokaryotic cells, found in bacteria and archaea, lack a membrane-bound nucleus. Their genetic material 
(DNA) is located in a region called the nucleoid. Prokaryotic cells are generally smaller (1-10 μm) and 
simpler in structure than eukaryotic cells.

Eukaryotic cells, found in plants, animals, fungi, and protists, contain a membrane-bound nucleus that 
houses the genetic material. They also contain various membrane-bound organelles.

The nucleus is the control center of the cell and contains the cell's DNA organized into chromosomes. 
The nuclear envelope has pores that regulate the movement of molecules between the nucleus and cytoplasm.

Mitochondria are called the powerhouse of the cell because they produce ATP (adenosine triphosphate) 
through cellular respiration. They have a double membrane, and the inner membrane is folded into cristae.

The endoplasmic reticulum (ER) is a network of membranes. The rough ER is studded with ribosomes and 
synthesizes proteins. The smooth ER synthesizes lipids and detoxifies harmful substances.

The Golgi apparatus processes, packages, and ships proteins and lipids to their final destinations, 
acting like a post office. Ribosomes synthesize proteins and are found free in the cytoplasm or attached 
to the rough ER. Lysosomes contain digestive enzymes that break down waste materials.

Plant cells additionally have a rigid cell wall made of cellulose, chloroplasts for photosynthesis, 
and a large central vacuole for storage and maintaining turgor pressure.
""",
        "Photosynthesis": """
Photosynthesis is the process by which green plants, algae, and some bacteria convert light energy, 
water, and carbon dioxide into glucose and oxygen. It is the primary source of energy for almost all 
life on Earth.

The overall chemical equation for photosynthesis is:
6CO2 + 6H2O + light energy → C6H12O6 + 6O2

Photosynthesis occurs in the chloroplasts of plant cells. Chloroplasts contain a green pigment called 
chlorophyll that absorbs light energy, particularly in the red and blue regions of the visible spectrum.

Photosynthesis consists of two main stages: the light-dependent reactions and the light-independent 
reactions (Calvin cycle).

The light-dependent reactions occur in the thylakoid membranes. Light energy is absorbed by chlorophyll 
and used to split water molecules (photolysis), releasing oxygen as a byproduct. The energy is used to 
produce ATP and NADPH, which are used in the next stage.

The Calvin cycle (light-independent reactions) occurs in the stroma of the chloroplast. Carbon dioxide 
from the atmosphere is fixed (incorporated) into organic molecules using the ATP and NADPH from the 
light reactions. The enzyme RuBisCO catalyzes carbon fixation. The end product is glucose.

Factors that affect the rate of photosynthesis include light intensity, carbon dioxide concentration, 
temperature, and water availability. Increasing any of these factors (up to an optimum) increases the 
rate of photosynthesis.
"""
    },
    "Mathematics": {
        "Calculus — Differentiation": """
Differentiation is a fundamental operation in calculus that finds the rate of change of a function 
with respect to one of its variables. The derivative of a function represents its instantaneous rate 
of change at any given point.

The derivative of a function f(x) is defined as the limit:
f'(x) = lim(h→0) [f(x+h) - f(x)] / h

This represents the slope of the tangent line to the curve y = f(x) at any point x.

Basic differentiation rules include:
- Power Rule: d/dx(x^n) = n·x^(n-1)
- Constant Rule: d/dx(c) = 0
- Sum Rule: d/dx(f + g) = f' + g'
- Product Rule: d/dx(f·g) = f'g + fg'
- Chain Rule: d/dx(f(g(x))) = f'(g(x))·g'(x)
- Quotient Rule: d/dx(f/g) = (f'g - fg') / g²

Derivatives of common functions:
- d/dx(sin x) = cos x
- d/dx(cos x) = -sin x
- d/dx(e^x) = e^x
- d/dx(ln x) = 1/x

Applications of differentiation include finding maximum and minimum values of functions (optimization), 
determining the velocity and acceleration of moving objects, analyzing the shape of curves (concavity), 
solving related rates problems, and approximating function values using linearization.

A function is increasing where its derivative is positive and decreasing where its derivative is negative. 
At a local maximum or minimum, the derivative equals zero (critical point). The second derivative test 
determines whether a critical point is a maximum (f'' < 0) or minimum (f'' > 0).
""",
        "Statistics": """
Statistics is the branch of mathematics that deals with the collection, analysis, interpretation, 
presentation, and organization of data. It is divided into descriptive statistics and inferential statistics.

Descriptive statistics summarize and describe the features of a dataset. Key measures include:

Measures of Central Tendency describe the center of a dataset:
- Mean: The arithmetic average, calculated as the sum of all values divided by the number of values.
- Median: The middle value when data is arranged in ascending order. It is resistant to outliers.
- Mode: The value that appears most frequently in the dataset.

Measures of Dispersion describe the spread of data:
- Range: The difference between the maximum and minimum values.
- Variance: The average of the squared differences from the mean.
- Standard Deviation: The square root of variance, measured in the same units as the data.
- Interquartile Range (IQR): The difference between the 75th and 25th percentiles.

Probability is the measure of the likelihood of an event occurring, expressed as a value between 0 and 1. 
The probability of an event A is P(A) = number of favorable outcomes / total number of outcomes.

Normal Distribution (Bell Curve): A symmetric, bell-shaped probability distribution defined by its mean 
and standard deviation. About 68% of data falls within one standard deviation of the mean, 95% within 
two standard deviations, and 99.7% within three (the empirical rule or 68-95-99.7 rule).

Correlation measures the strength and direction of the linear relationship between two variables, 
ranging from -1 (perfect negative correlation) to +1 (perfect positive correlation). A value of 0 
indicates no linear correlation.
"""
    }
}


# ─────────────────────────────────────────────────────────────
# SECTION 2: NLP UTILITIES
# ─────────────────────────────────────────────────────────────

STOPWORDS = {
    'a','an','the','and','or','but','in','on','at','to','for','of','with',
    'by','is','are','was','were','be','been','being','have','has','had',
    'do','does','did','will','would','should','could','may','might','shall',
    'that','this','these','those','it','its','they','them','their','we',
    'our','you','your','he','she','his','her','also','as','from','than',
    'into','which','when','where','who','what','how','all','each','every',
    'both','few','more','most','other','some','such','not','no','nor',
    'so','yet','whether','if','then','up','out','about','through','during'
}

def tokenize(text: str) -> list:
    """Split text into lowercase word tokens, removing punctuation."""
    return re.findall(r'\b[a-z]{3,}\b', text.lower())

def remove_stopwords(tokens: list) -> list:
    """Remove common stopwords from token list."""
    return [t for t in tokens if t not in STOPWORDS]

def get_sentences(text: str) -> list:
    """Split text into sentences."""
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    return [s.strip() for s in sentences if len(s.strip()) > 20]

def compute_tfidf(corpus: list) -> dict:
    """
    Compute TF-IDF scores for all tokens across corpus of documents.
    corpus: list of strings (paragraphs / sentences)
    returns: dict {token: tfidf_score}
    """
    N = len(corpus)
    tf_total = Counter()
    df = defaultdict(int)

    for doc in corpus:
        tokens = remove_stopwords(tokenize(doc))
        seen = set()
        for t in tokens:
            tf_total[t] += 1
            if t not in seen:
                df[t] += 1
                seen.add(t)

    max_tf = max(tf_total.values()) if tf_total else 1
    tfidf = {}
    for term, tf in tf_total.items():
        score = (tf / max_tf) * math.log((N + 1) / (df[term] + 1))
        tfidf[term] = round(score, 4)
    return dict(sorted(tfidf.items(), key=lambda x: x[1], reverse=True))

def extract_keywords(text: str, top_n: int = 8) -> list:
    """Extract top N keywords from text using TF-IDF."""
    sentences = get_sentences(text)
    tfidf = compute_tfidf(sentences)
    return list(tfidf.keys())[:top_n]


# ─────────────────────────────────────────────────────────────
# SECTION 3: FEATURE 1 — QUESTION ANSWERING
# ─────────────────────────────────────────────────────────────

def answer_question(subject: str, topic: str, question: str) -> str:
    """
    Rule-based QA: find the most relevant sentence(s) in the topic
    text that best match the user's question using keyword overlap scoring.
    """
    text = SUBJECTS.get(subject, {}).get(topic, "")
    if not text:
        return "Topic not found in the knowledge base."

    question_tokens = set(remove_stopwords(tokenize(question)))
    sentences = get_sentences(text)

    scored = []
    for sent in sentences:
        sent_tokens = set(remove_stopwords(tokenize(sent)))
        overlap = len(question_tokens & sent_tokens)
        if overlap > 0:
            scored.append((overlap, sent))

    scored.sort(key=lambda x: x[0], reverse=True)

    if not scored:
        return f"No direct answer found. Here is an overview of {topic}:\n{sentences[0]}"

    # Return top 2 most relevant sentences
    top = [s for _, s in scored[:2]]
    return " ".join(top)


# ─────────────────────────────────────────────────────────────
# SECTION 4: FEATURE 2 — AUTO SUMMARIZER
# ─────────────────────────────────────────────────────────────

def generate_summary(subject: str, topic: str) -> str:
    """
    Extractive summarization using sentence scoring.
    Scores each sentence based on:
    1. TF-IDF keyword presence
    2. Sentence position (first sentences score higher)
    3. Sentence length preference (medium-length sentences)
    """
    text = SUBJECTS.get(subject, {}).get(topic, "")
    if not text:
        return "Topic not found."

    sentences = get_sentences(text)
    keywords = extract_keywords(text, top_n=12)
    kw_set = set(keywords)

    scored = []
    for i, sent in enumerate(sentences):
        tokens = set(remove_stopwords(tokenize(sent)))
        keyword_score = len(tokens & kw_set) / (len(kw_set) + 1)
        position_score = 1.0 if i == 0 else (0.8 if i == 1 else 0.5)
        length = len(sent.split())
        length_score = 1.0 if 10 <= length <= 30 else 0.6
        total = keyword_score * 0.5 + position_score * 0.3 + length_score * 0.2
        scored.append((total, sent))

    scored.sort(key=lambda x: x[0], reverse=True)

    # Pick top 4 sentences, restore original order
    top_sents = set(s for _, s in scored[:4])
    summary_sents = [s for s in sentences if s in top_sents]

    return " ".join(summary_sents)


# ─────────────────────────────────────────────────────────────
# SECTION 5: FEATURE 3 — MCQ GENERATOR
# ─────────────────────────────────────────────────────────────

# Fact patterns: regex → (question template, answer extractor)
FACT_PATTERNS = [
    # "X is defined as Y"  /  "X is Y"
    (re.compile(r'([A-Z][^,\.]+?)\s+(?:is|are)\s+(?:defined as|known as|called)\s+([^,\.]+)', re.IGNORECASE),
     lambda m: (f"What is {m.group(1).strip()}?", m.group(2).strip())),

    # "X = Y" formula
    (re.compile(r'([A-Z][a-zA-Z\s]+?)\s*=\s*([a-zA-Z0-9\+\-\·\/\^\ ]+)', re.IGNORECASE),
     lambda m: (f"What is the formula for {m.group(1).strip()}?", m.group(2).strip())),

    # "X states that Y"
    (re.compile(r'((?:First|Second|Third|Zeroth)\s+Law[^,]+?)\s+states?\s+that\s+([^\.]+)', re.IGNORECASE),
     lambda m: (f"What does the {m.group(1).strip()} state?", m.group(2).strip()[:80])),
]

def _generate_distractors(correct: str, topic_text: str, n: int = 3) -> list:
    """
    Generate plausible wrong options from topic text sentences.
    Picks short, meaningful phrases different from the correct answer.
    """
    sentences = get_sentences(topic_text)
    candidates = []
    for sent in sentences:
        # Extract short noun phrases / clauses as distractor candidates
        phrases = re.findall(r'\b[A-Z][a-z]+(?:\s+[a-z]+){0,4}', sent)
        for p in phrases:
            p = p.strip()
            if len(p) > 8 and p.lower() not in correct.lower() and p not in candidates:
                candidates.append(p)

    random.shuffle(candidates)
    return candidates[:n]

def generate_mcqs(subject: str, topic: str, num_questions: int = 3) -> list:
    """
    Template-based MCQ generation.
    Extracts factual statements → creates questions with 4 options (A-D).
    """
    text = SUBJECTS.get(subject, {}).get(topic, "")
    if not text:
        return []

    qa_pairs = []
    for pattern, extractor in FACT_PATTERNS:
        for match in pattern.finditer(text):
            try:
                question, answer = extractor(match)
                if len(answer) > 5 and len(question) > 10:
                    qa_pairs.append((question, answer))
            except Exception:
                continue

    # Also extract "X is Y" sentences directly
    simple = re.findall(r'([A-Z][^,\.]{10,50}?)\s+is\s+([^,\.]{10,60}?)\.', text)
    for subj_part, pred_part in simple:
        qa_pairs.append((f"What is {subj_part.strip()}?", pred_part.strip()))

    # Deduplicate and limit
    seen = set()
    unique_pairs = []
    for q, a in qa_pairs:
        key = q[:40]
        if key not in seen:
            seen.add(key)
            unique_pairs.append((q, a))

    random.seed(42)
    selected = unique_pairs[:num_questions]
    mcqs = []

    for q_num, (question, correct) in enumerate(selected, 1):
        distractors = _generate_distractors(correct, text, n=3)
        # Pad if not enough distractors
        fallback = ["None of the above", "All of the above", "Cannot be determined"]
        while len(distractors) < 3:
            distractors.append(fallback[len(distractors) % 3])

        options = [correct] + distractors[:3]
        random.shuffle(options)
        correct_letter = "ABCD"[options.index(correct)]

        mcqs.append({
            "number":  q_num,
            "question": question,
            "options":  {l: o for l, o in zip("ABCD", options)},
            "answer":   correct_letter,
            "correct_text": correct
        })

    return mcqs


# ─────────────────────────────────────────────────────────────
# SECTION 6: FEATURE 4 — SIMPLE EXPLAINER (ELI15)
# ─────────────────────────────────────────────────────────────

SIMPLE_VOCAB = {
    "acceleration":   "how fast speed changes",
    "inertia":        "tendency to stay still or keep moving",
    "entropy":        "amount of disorder/messiness",
    "electronegativity": "how strongly an atom pulls electrons",
    "ion":            "atom that gained or lost electrons (has a charge)",
    "organelle":      "tiny organ inside a cell",
    "photosynthesis": "how plants make food from sunlight",
    "derivative":     "the rate of change (slope) of a curve",
    "differentiation":"finding how fast something changes",
    "correlation":    "how closely two things move together",
    "variance":       "how spread out the numbers are from the average",
    "nucleus":        "control center / brain of the cell",
    "chloroplast":    "the solar panel of a plant cell",
    "mitochondria":   "powerhouse/battery factory of the cell",
    "valence":        "outer shell that forms bonds with other atoms",
    "isotope":        "same element but different number of neutrons",
    "catalyst":       "something that speeds up a reaction without being used up",
}

def explain_simply(subject: str, topic: str) -> str:
    """
    Generate a simple ELI15 explanation.
    Strategy:
    1. Take first 2 key sentences
    2. Replace technical words with simple vocabulary
    3. Add a real-world analogy
    """
    text = SUBJECTS.get(subject, {}).get(topic, "")
    if not text:
        return "Topic not found."

    sentences = get_sentences(text)
    # Take intro sentences (first 2 non-trivial)
    intro = " ".join(sentences[:2])

    # Replace technical terms with simple vocab
    simplified = intro
    for term, simple in SIMPLE_VOCAB.items():
        pattern = re.compile(r'\b' + re.escape(term) + r'\b', re.IGNORECASE)
        simplified = pattern.sub(f"{term} ({simple})", simplified, count=1)

    # Pick analogy based on topic keywords
    analogies = {
        "Newton": "Think of it like this: when you're sitting on a skateboard and push off a wall, you roll backward — that's Newton's Third Law in action!",
        "Thermodynamics": "Imagine your room getting messier over time — entropy always increases unless you put in effort to tidy it up!",
        "Periodic Table": "Think of the periodic table like a well-organized bookshelf where books (elements) are grouped by genre (properties).",
        "Bonding": "Ionic bonding is like a transfer — one player gives away their jersey, the other keeps it. Covalent bonding is like sharing a bicycle.",
        "Cell": "Think of a cell like a tiny city: the nucleus is the city hall, mitochondria are power plants, and ribosomes are factories.",
        "Photosynthesis": "Plants are like little solar-powered food factories — they take sunlight, water, and air and bake their own food (glucose)!",
        "Calculus": "A derivative tells you how steep a hill is at any exact point — not the average slope, but the exact steepness right there.",
        "Statistics": "Standard deviation is like asking: on average, how far do students' test scores wander away from the class average?",
    }

    analogy = ""
    for key, text_analogy in analogies.items():
        if key.lower() in topic.lower() or key.lower() in simplified.lower():
            analogy = "\n\n💡 ANALOGY: " + text_analogy
            break

    return simplified + analogy


# ─────────────────────────────────────────────────────────────
# SECTION 7: FEATURE 5 — STUDY NOTES GENERATOR
# ─────────────────────────────────────────────────────────────

def generate_notes(subject: str, topic: str) -> list:
    """
    Generate structured bullet-point study notes.
    Strategy:
    1. Extract all sentences
    2. Score by keyword importance
    3. Return as formatted bullet points grouped by sub-topic
    """
    text = SUBJECTS.get(subject, {}).get(topic, "")
    if not text:
        return []

    sentences = get_sentences(text)
    keywords = extract_keywords(text, top_n=10)
    kw_set = set(keywords)

    notes = []
    for sent in sentences:
        tokens = set(remove_stopwords(tokenize(sent)))
        score = len(tokens & kw_set)
        if score >= 1 and len(sent.split()) >= 8:
            # Trim to key clause if too long
            clean = sent.strip()
            if len(clean) > 120:
                clean = clean[:117] + "..."
            notes.append((score, clean))

    notes.sort(key=lambda x: x[0], reverse=True)
    return [note for _, note in notes[:8]]


# ─────────────────────────────────────────────────────────────
# SECTION 8: TEXT MINING ANALYTICS
# ─────────────────────────────────────────────────────────────

def vocabulary_analysis() -> dict:
    """Compute vocabulary statistics across all subject content."""
    all_tokens = []
    per_subject = {}

    for subj, topics in SUBJECTS.items():
        subj_tokens = []
        for topic_text in topics.values():
            tokens = remove_stopwords(tokenize(topic_text))
            subj_tokens.extend(tokens)
            all_tokens.extend(tokens)
        per_subject[subj] = {
            "total_words": len(subj_tokens),
            "unique_words": len(set(subj_tokens)),
            "top_terms": Counter(subj_tokens).most_common(5)
        }

    return {
        "global_vocab_size": len(set(all_tokens)),
        "global_total_words": len(all_tokens),
        "per_subject": per_subject
    }


def cross_subject_tfidf() -> dict:
    """Apply TF-IDF across all subjects to find distinguishing terms."""
    subject_texts = {
        subj: " ".join(topics.values())
        for subj, topics in SUBJECTS.items()
    }
    corpus = list(subject_texts.values())
    tfidf = compute_tfidf(corpus)
    return dict(list(tfidf.items())[:15])


def sentence_length_analysis() -> dict:
    """Analyze average sentence length per subject."""
    results = {}
    for subj, topics in SUBJECTS.items():
        lengths = []
        for text in topics.values():
            for sent in get_sentences(text):
                lengths.append(len(sent.split()))
        avg = sum(lengths) / len(lengths) if lengths else 0
        results[subj] = {
            "avg_sentence_length": round(avg, 1),
            "total_sentences": len(lengths)
        }
    return results


# ─────────────────────────────────────────────────────────────
# SECTION 9: DEMO RUNNER — OUTPUT ALL FEATURES
# ─────────────────────────────────────────────────────────────

def print_section(title: str, char: str = "="):
    width = 65
    print(f"\n{char * width}")
    print(f"  {title}")
    print(f"{char * width}")


def demo_all_features():
    print("\n" + "█" * 65)
    print("   AI STUDY ASSISTANT — Text Mining Project")
    print("   Generative AI: Notes · Summary · MCQ · Q&A · Explainer")
    print("█" * 65)

    # ── Demo 1: Ask Question ──────────────────────────────────
    print_section("FEATURE 1: QUESTION ANSWERING")
    test_questions = [
        ("Physics", "Newton's Laws of Motion", "What is the Second Law of Motion?"),
        ("Chemistry", "Periodic Table", "What are groups in the periodic table?"),
        ("Biology", "Cell Structure", "What is the function of mitochondria?"),
        ("Mathematics", "Calculus — Differentiation", "What is the power rule?"),
    ]
    for subj, topic, q in test_questions:
        print(f"\n  Q [{subj} | {topic}]: {q}")
        answer = answer_question(subj, topic, q)
        print(f"  A: {answer[:200]}{'...' if len(answer) > 200 else ''}")

    # ── Demo 2: Summary ───────────────────────────────────────
    print_section("FEATURE 2: AUTO SUMMARIZER (Extractive)")
    for subj, topic in [("Biology", "Photosynthesis"), ("Chemistry", "Chemical Bonding"),
                         ("Mathematics", "Statistics")]:
        print(f"\n  [{subj}] {topic} — SUMMARY:")
        summary = generate_summary(subj, topic)
        print(f"  {summary[:300]}...")

    # ── Demo 3: MCQs ──────────────────────────────────────────
    print_section("FEATURE 3: AUTO-GENERATED MCQs")
    for subj, topic in [("Physics", "Newton's Laws of Motion"),
                         ("Biology", "Cell Structure"),
                         ("Mathematics", "Statistics")]:
        print(f"\n  [{subj}] {topic}")
        mcqs = generate_mcqs(subj, topic, num_questions=2)
        for mcq in mcqs:
            print(f"\n  Q{mcq['number']}. {mcq['question']}")
            for letter, option in mcq['options'].items():
                marker = " ✔" if letter == mcq['answer'] else ""
                print(f"       {letter}) {option}{marker}")
            print(f"       Answer: {mcq['answer']}) {mcq['correct_text'][:60]}")

    # ── Demo 4: Simple Explainer ──────────────────────────────
    print_section("FEATURE 4: EXPLAIN SIMPLY (ELI15)")
    for subj, topic in [("Physics", "Thermodynamics"),
                         ("Biology", "Cell Structure"),
                         ("Chemistry", "Chemical Bonding"),
                         ("Mathematics", "Calculus — Differentiation")]:
        print(f"\n  [{subj}] Explain {topic} Simply:")
        explanation = explain_simply(subj, topic)
        print(f"  {explanation[:350]}...")

    # ── Demo 5: Study Notes ───────────────────────────────────
    print_section("FEATURE 5: STUDY NOTES GENERATOR")
    for subj, topic in [("Physics", "Newton's Laws of Motion"),
                         ("Biology", "Photosynthesis")]:
        print(f"\n  [{subj}] {topic} — NOTES:")
        notes = generate_notes(subj, topic)
        for i, note in enumerate(notes[:5], 1):
            print(f"  {i}. {note}")

    # ── Text Mining Analytics ─────────────────────────────────
    print_section("TEXT MINING ANALYTICS")

    print("\n  [A] Vocabulary Analysis per Subject:")
    vocab = vocabulary_analysis()
    print(f"  Global Vocabulary Size : {vocab['global_vocab_size']} unique terms")
    print(f"  Global Total Words     : {vocab['global_total_words']}")
    print()
    for subj, stats in vocab['per_subject'].items():
        print(f"  {subj:<15} | Total: {stats['total_words']:>4} | "
              f"Unique: {stats['unique_words']:>4} | "
              f"Top: {', '.join(t for t,_ in stats['top_terms'][:3])}")

    print("\n  [B] Cross-Subject TF-IDF Top Keywords:")
    tfidf_results = cross_subject_tfidf()
    for i, (term, score) in enumerate(list(tfidf_results.items())[:10], 1):
        print(f"  {i:<3} {term:<22} {score:.4f}")

    print("\n  [C] Sentence Length Analysis:")
    lengths = sentence_length_analysis()
    for subj, stats in lengths.items():
        print(f"  {subj:<15} | Avg Length: {stats['avg_sentence_length']:>5} words "
              f"| Total Sentences: {stats['total_sentences']}")

    # ── Summary ───────────────────────────────────────────────
    print_section("SYSTEM SUMMARY", "─")
    print(f"  Subjects Available    : {len(SUBJECTS)}")
    print(f"  Topics Available      : {sum(len(t) for t in SUBJECTS.values())}")
    total_meds = sum(len(get_sentences(' '.join(t.values()))) for t in SUBJECTS.values())
    print(f"  Total Sentences       : {total_meds}")
    print(f"  Vocabulary Size       : {vocabulary_analysis()['global_vocab_size']} terms")
    print(f"  Features Implemented  : 5 (QA · Summary · MCQ · ELI15 · Notes)")
    print(f"  Status                : COMPLETED SUCCESSFULLY")
    print("─" * 65)


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    demo_all_features()