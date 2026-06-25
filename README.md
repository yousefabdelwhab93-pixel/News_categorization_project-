# 📰 The Categorizer — News Categorization Model

A machine learning web app that automatically classifies news articles into one of five categories: **business**, **entertainment**, **politics**, **sport**, or **tech**.

> Built for the *Route AI/ML Final Projects* course — **Project 3.11: News Categorization Model** (Difficulty: Easy to Medium).

---

## 📋 Project Description

This project trains a multi-class text classifier on the BBC News dataset and serves it through an interactive Streamlit interface. Users can paste raw article text, fetch an article directly from a URL, or upload a `.txt` file, and the app returns the predicted news category along with a confidence score and a full probability breakdown across all five categories.

**Model:** TF-IDF vectorization (unigrams + bigrams) + Linear SVM (calibrated for probability outputs), selected per the project's recommendation that this classic combination performs strongly on this task. A DistilBERT fine-tuning template is also included in the notebook as an optional, more advanced comparison.

**Performance on held-out test data:**
| Metric | Score |
|---|---|
| Accuracy | 97.9% |
| Macro F1-score | 97.9% |

---

## 🔗 Demo / Deployed App

> _Add your Streamlit Cloud URL here after deployment, e.g.:_
> `https://your-app-name.streamlit.app`

(Not yet deployed — see [Deployment](#-deployment-bonus) section below.)

---

## 🗂️ Dataset

**BBC News Article Classification Dataset**
- 2,225 news articles from the BBC News website (2004–2005)
- 5 balanced categories: `business`, `entertainment`, `politics`, `sport`, `tech`
- Format: CSV with two columns — `category` and `text`
- Original source: D. Greene and P. Cunningham, "Practical Solutions to the Problem of Diagonal Dominance in Kernel Document Clustering" (2006). Publicly mirrored on GitHub/Kaggle.

The raw dataset used for training is at `data/bbc-text.csv` (referenced by the training notebook, not required to run the Streamlit app itself — only the exported model artifacts are needed for inference).

---

## 📁 Repository Structure

```
project_root/
├── app.py                          # Streamlit entry point
├── model/
│   ├── __init__.py
│   ├── predict.py                  # Loads model, exposes inference(data)
│   └── preprocess.py                # Text cleaning + URL extraction helpers
├── model_artifacts/
│   ├── news_classifier.pkl         # Trained, calibrated Linear SVM
│   ├── tfidf_vectorizer.pkl        # Fitted TF-IDF vectorizer
│   └── label_encoder.pkl           # Category label encoder
├── News_Categorization_Notebook.ipynb   # Full experimentation pipeline
├── requirements.txt
├── CONTRIBUTIONS.md
├── .gitignore
└── README.md
```

---

## ⚙️ How to Run Locally

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>
```

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv
source venv/bin/activate      # On Windows: venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit app
```bash
streamlit run app.py
```

The app will open automatically in your browser at `http://localhost:8501`.

### (Optional) Re-run the training notebook
```bash
jupyter notebook News_Categorization_Notebook.ipynb
```
This regenerates the model artifacts in `model_artifacts/` if you want to retrain or experiment with different hyperparameters.

---

## 🖥️ Using the App

1. Choose an input method: **paste text**, **fetch from URL**, or **upload a `.txt` file**.
2. Click **Classify Story**.
3. View the predicted category, confidence score, and the full probability breakdown across all 5 beats.

---

## 🧠 Modeling Approach

| Step | Details |
|---|---|
| Preprocessing | Lowercasing, punctuation/digit removal, stopword removal, lemmatization |
| Vectorization | TF-IDF, max 10,000 features, unigrams + bigrams, sublinear TF scaling |
| Models compared | Multinomial Naive Bayes, Logistic Regression, Linear SVM |
| Final model | Linear SVM (`C=1`, tuned via `GridSearchCV`, 5-fold CV), wrapped in `CalibratedClassifierCV` for probability outputs |
| Evaluation | Accuracy, macro F1, per-class precision/recall/F1, confusion matrix |

**Known challenge — overlapping categories:** the model occasionally confuses `business` with `politics` or `tech`, since these beats share vocabulary (e.g. economic policy, corporate technology). This is discussed in detail in the notebook's evaluation section.

---

## 🚀 Deployment (Bonus)

To deploy on Streamlit Cloud:
1. Push this repository to GitHub (must be public).
2. Go to [streamlit.io/cloud](https://streamlit.io/cloud) and connect your GitHub account.
3. Select this repository and set `app.py` as the entry point.
4. Deploy — your app will be available at a public `*.streamlit.app` URL.

---

## 👥 Team Contributions

See [`CONTRIBUTIONS.md`](./CONTRIBUTIONS.md) for a breakdown of each member's work.

---

## 📜 License & Notes

This project is for educational purposes as part of the Route AI/ML Final Projects coursework. The BBC News dataset is used under its original public research/educational license.
