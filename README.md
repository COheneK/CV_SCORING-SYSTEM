# AI CV Scoring System (Bias-Reduced)

This project scores a candidate's CV against a job description using a semantic
similarity model. It includes bias-prevention techniques using a Meta/Facebook AI
embedding model and custom fairness rules.

---

## 🚀 Features
- Removes personal info (name titles, nationality, age, address)  
- Detects and penalizes bias-heavy attributes  
- Uses Sentence Transformers for semantic matching  
- Generates a similarity score and explanation  
- Easy to extend & integrate into HR tools  

---

## Run locally

Install requirements:
pip install -r requirements.txt

Run the example:
python cv_scoring.py

---

## 📂 Project Structure
