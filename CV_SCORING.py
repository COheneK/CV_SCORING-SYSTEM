from __future__ import annotations
import re
import numpy as np
from typing import Dict, Any
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# -------------------------------
# Load Meta/Facebook AI Embeddings
# -------------------------------
# Choose a bias-reduced text encoder model
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
encoder = SentenceTransformer(MODEL_NAME)


# -------------------------------
# 1. Strip Bias-Triggering Personal Info
# -------------------------------
PERSONAL_PATTERNS = [
    r"\bMr\b", r"\bMrs\b", r"\bMiss\b", r"\bMs\b", r"\bSir\b",
    r"\bNationality:.*", r"\bGender:.*", r"\bAge:.*", r"\bDOB:.*",
    r"\bPhone:.*", r"\bAddress:.*"
]

def remove_personal_info(text: str) -> str:
    clean = text
    for pat in PERSONAL_PATTERNS:
        clean = re.sub(pat, "", clean, flags=re.IGNORECASE)
    return clean


# -------------------------------
# 2. Optional: detect bias-heavy words
# -------------------------------
BIAS_WORDS = [
    "male", "female", "christian", "muslim", "hindu",
    "ghanaian", "nigerian", "american", "african", "asian"
]

def fairness_penalty(text: str) -> float:
    penalize = any(bw in text.lower() for bw in BIAS_WORDS)
    return 0.90 if penalize else 1.00


# -------------------------------
# 3. Embed text using Meta AI model
# -------------------------------
def embed(text: str) -> np.ndarray:
    return encoder.encode(text, convert_to_numpy=True)


# -------------------------------
# 4. Score a candidate CV against a job role
# -------------------------------
def score_candidate(cv_text: str, role_description: str) -> Dict[str, Any]:
    # Remove personal info
    clean_cv = remove_personal_info(cv_text)

    # Compute embeddings
    cv_vec = embed(clean_cv)
    role_vec = embed(role_description)

    # Compute semantic similarity
    sim = float(cosine_similarity([cv_vec], [role_vec])[0][0])

    # Apply fairness correction
    sim *= fairness_penalty(cv_text)

    # Explanation (very basic, can be expanded using keyphrases)
    explanation = []
    if sim > 0.80:
        explanation.append("Strong skills alignment with role requirements.")
    elif sim > 0.60:
        explanation.append("Moderate match; candidate has relevant experience.")
    else:
        explanation.append("Low match; skills differ from role emphasis.")

    return {
        "score": round(sim, 3),
        "explanations": explanation
    }



# -------------------------------
# Example/test usage
# -------------------------------
if __name__ == "__main__":
    # Put your quick test here — it runs only when this file is executed directly.
    cv = """
    Name: Michael Doe
    Nationality: Ghanaian
    Experience: 4 years backend development using Node.js, Express, MongoDB.
    Worked on large-scale distributed systems.
    """

    role = """
    We are hiring a Backend Developer with strong experience in Node.js,
    REST APIs, NoSQL databases, and scalable architecture.
    """

    result = score_candidate(cv, role)
    print("Result:", result)


