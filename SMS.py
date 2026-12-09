"""
Assignment 1: Framing the SMS Spam Detection Problem
Domain : Text Mining | Dataset: UCI SMS Spam Collection
Student: DARSHAN M S   USN: P26E03DE009

Run:   pip install streamlit scikit-learn pandas numpy matplotlib scipy
       streamlit run sms_spam_app.py

Pages (map to the assignment parts)
  1. Part A - Problem Framing
  2. Part B - Data Assessment (duplicates, length, punctuation, special chars, class balance)
  3. Part C - Text Preprocessing (interactive step-by-step demo)
  4. Part D - Train & Evaluate (Naive Bayes + threshold tuning + CV + top words)
  5. Model Comparison (NB variants vs LogReg vs SVM)
  6. Live Prediction (with word-level explanation)
  7. Batch Prediction & Export (CSV + model download)
"""
import io
import pickle
import random
import re
import string
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy import sparse
from sklearn.feature_extraction.text import (ENGLISH_STOP_WORDS, CountVectorizer,
                                             TfidfVectorizer)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
                             classification_report, confusion_matrix, f1_score,
                             matthews_corrcoef, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import BernoulliNB, ComplementNB, MultinomialNB
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import LinearSVC

st.set_page_config(page_title="SMS Spam Detector", page_icon="📩", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 1.5rem;}
div[data-testid="stMetric"] {background:#f5f7fb; border-radius:10px; padding:10px 14px;
                             border:1px solid #e3e8f0;}
.spam-box {background:#ffe5e5; border-left:6px solid #d62728; padding:14px; border-radius:6px;}
.ham-box  {background:#e6f7ea; border-left:6px solid #2ca02c; padding:14px; border-radius:6px;}
</style>""", unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# 1. TEXT PREPROCESSING UTILITIES
# ----------------------------------------------------------------------------
URL_RE = re.compile(r"(https?://\S+|www\.\S+|\b\w+\.(?:com|net|org|co\.uk)\S*)", re.I)
CURR_RE = re.compile(r"[£$€]\s?\d[\d,.]*")
PHONE_RE = re.compile(r"\b\d{9,}\b")
NUM_RE = re.compile(r"\b\d+\b")
STOP = set(ENGLISH_STOP_WORDS) - {"free", "call", "now", "win", "claim"}
META_COLS = ["char_len", "word_cnt", "digit_cnt", "upper_ratio", "punct_cnt",
             "has_url", "has_currency", "exclaim_cnt"]


def light_stem(w):
    """Very small suffix stemmer (keeps the project dependency-free / offline)."""
    for suf in ("ingly", "edly", "ing", "ed", "ly", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[: -len(suf)]
    return w


def clean_steps(text, o):
    """Return list of (step name, text after step). Last item is the final text."""
    steps, t = [("Raw message", text)], str(text)
    if o["lower"]:
        t = t.lower(); steps.append(("Lower-casing", t))
    if o["tokens"]:
        t = URL_RE.sub(" urltoken ", t)
        t = CURR_RE.sub(" currtoken ", t)
        t = PHONE_RE.sub(" phonetoken ", t)
        t = NUM_RE.sub(" numtoken ", t)
        steps.append(("Replace URL / currency / phone / numbers with tokens", t))
    if o["punct"]:
        t = re.sub(r"[^a-zA-Z\s]", " ", t); steps.append(("Remove punctuation & special chars", t))
    t = re.sub(r"\s+", " ", t).strip()
    words = t.split()
    if o["stop"]:
        words = [w for w in words if w.lower() not in STOP]
        steps.append(("Remove stop-words", " ".join(words)))
    if o["stem"]:
        words = [light_stem(w) for w in words]
        steps.append(("Stemming", " ".join(words)))
    steps.append(("Final tokens", " ".join(words)))
    return steps


def clean_text(text, o):
    return clean_steps(text, o)[-1][1]


def meta_features(texts):
    rows = []
    for t in texts:
        t = str(t); n = len(t) or 1
        rows.append([len(t), len(t.split()), sum(c.isdigit() for c in t),
                     sum(c.isupper() for c in t) / n,
                     sum(c in string.punctuation for c in t),
                     int(bool(URL_RE.search(t))), int(bool(CURR_RE.search(t))), t.count("!")])
    return pd.DataFrame(rows, columns=META_COLS)


# ----------------------------------------------------------------------------
# 2. DATA LOADING (UCI file / CSV / built-in demo generator)
# ----------------------------------------------------------------------------
def parse_dataset(raw: bytes):
    text = raw.decode("utf-8", errors="ignore")
    first = text.splitlines()[0] if text else ""
    if "\t" in first:   # original UCI format: label<TAB>message
        df = pd.read_csv(io.StringIO(text), sep="\t", header=None,
                         names=["label", "text"], quoting=3, on_bad_lines="skip")
    else:               # Kaggle-style CSV (v1,v2 / Category,Message / label,text)
        df = pd.read_csv(io.StringIO(text), on_bad_lines="skip")
        low = {c.lower(): c for c in df.columns}
        lab = next((low[k] for k in ("label", "v1", "category", "class") if k in low), df.columns[0])
        msg = next((low[k] for k in ("text", "v2", "message", "sms") if k in low), df.columns[1])
        df = df[[lab, msg]].rename(columns={lab: "label", msg: "text"})
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df = df[df["label"].isin(["ham", "spam"])].dropna().reset_index(drop=True)
    df["y"] = (df["label"] == "spam").astype(int)
    return df


@st.cache_data(show_spinner=False)
def make_demo_dataset(n=2400, seed=7):
    rnd = random.Random(seed)
    prizes = ["iPhone 15", "holiday trip", "£500 voucher", "new car", "cash prize"]
    doms = ["win-big", "freeprize", "claim-now", "bank-verify", "mobi-deals"]
    items = ["shoes", "phones", "laptops", "watches", "tickets"]
    spam_t = [
        "WINNER!! You have been selected to receive a £{n} prize. Call {p} now to claim. T&Cs apply",
        "Congratulations! You've won a free {pr}. Text WIN to {s} to claim now!!",
        "URGENT! Your account has been suspended. Verify at http://{d}.com/{x} immediately",
        "Free entry in a weekly competition to win {pr}! Txt {k} to {s}. 18+ only",
        "You have 1 new voicemail. Call {p} to listen. Reply STOP to opt out",
        "Get {n2}% discount on all {it} today only!! Visit www.{d}.com",
        "Claim your £{n} cash bonus now. Limited offer! Call {p}",
        "FREE ringtone! Reply {k} to {s} now. Subscription £{n2}/week"]
    ham_t = [
        "Hey are you coming to {pl} tonight?", "Ok see you at {t}", "Can you pick up {it} on the way home",
        "Lol that was so funny, can't stop laughing", "I'll call you after the meeting, running late",
        "Thanks for the dinner yesterday, it was lovely", "Did you finish the {sb} assignment? Send me the notes",
        "Mom says come home early for {ml}", "Happy birthday {nm}! Have a great day",
        "Meeting moved to {t}, please bring the report", "I am at {pl} now, where are you?",
        "Don't forget to submit the {sb} record book tomorrow", "Nope. I'll text you when I reach",
        "Good morning! Hope you slept well", "Let's study for {sb} together at the library"]
    fill = lambda: dict(
        n=rnd.choice([100, 250, 500, 1000, 5000]), n2=rnd.choice([10, 25, 50, 70]),
        p="0" + "".join(str(rnd.randint(0, 9)) for _ in range(10)),
        s=str(rnd.choice([80062, 85023, 87121, 88888])), x=rnd.randint(100, 999),
        k=rnd.choice(["WIN", "YES", "CASH", "TONE"]), pr=rnd.choice(prizes), d=rnd.choice(doms),
        it=rnd.choice(items), pl=rnd.choice(["college", "the mall", "home", "the gym", "canteen"]),
        t=rnd.choice(["5pm", "7:30", "noon", "9am"]), sb=rnd.choice(["ML", "DBMS", "maths", "OS"]),
        ml=rnd.choice(["dinner", "lunch"]), nm=rnd.choice(["Ravi", "Anu", "Kiran", "Sneha"]))
    rows = []
    for _ in range(n):
        if rnd.random() < 0.134:
            m, lab = rnd.choice(spam_t).format(**fill()), "spam"
            if rnd.random() < 0.3: m = m.upper()
        else:
            m, lab = rnd.choice(ham_t).format(**fill()), "ham"
            if rnd.random() < 0.2: m += rnd.choice([" :)", "...", " lol", " ok?"])
        rows.append((lab, m))
    df = pd.DataFrame(rows, columns=["label", "text"])
    df["y"] = (df["label"] == "spam").astype(int)
    return df


# ----------------------------------------------------------------------------
# 3. FEATURE EXTRACTION + MODELS + EVALUATION
# ----------------------------------------------------------------------------
MODELS = ["Multinomial Naive Bayes", "Complement Naive Bayes", "Bernoulli Naive Bayes",
          "Logistic Regression", "Linear SVM"]


def get_model(name, alpha):
    return {"Multinomial Naive Bayes": MultinomialNB(alpha=alpha),
            "Complement Naive Bayes": ComplementNB(alpha=alpha),
            "Bernoulli Naive Bayes": BernoulliNB(alpha=alpha),
            "Logistic Regression": LogisticRegression(max_iter=1000, C=1 / max(alpha, 1e-3)),
            "Linear SVM": LinearSVC(C=1 / max(alpha, 1e-3))}[name]


def get_scores(model, X):
    """Spam score in [0,1] for any model (proba, or sigmoid of decision function)."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return 1 / (1 + np.exp(-model.decision_function(X)))


def vectorize(texts, vec, scaler, o):
    X = vec.transform([clean_text(t, o) for t in texts])
    if scaler is not None:
        X = sparse.hstack([X, sparse.csr_matrix(scaler.transform(meta_features(texts)))]).tocsr()
    return X


def prepare(df, o):
    """Split the data, fit the vectorizer on TRAIN only (avoids leakage), return arrays."""
    tr, te = train_test_split(df, test_size=o["test"], stratify=df["y"], random_state=o["seed"])
    kw = dict(ngram_range=(1, o["ngram"]), max_features=o["maxf"], min_df=o["mindf"])
    vec = TfidfVectorizer(**kw) if o["vec"] == "TF-IDF" else CountVectorizer(**kw)
    vec.fit([clean_text(t, o) for t in tr["text"]])
    scaler = MinMaxScaler(clip=True).fit(meta_features(tr["text"])) if o["meta"] else None
    names = list(vec.get_feature_names_out()) + (META_COLS if o["meta"] else [])
    return dict(tr=tr, te=te, vec=vec, scaler=scaler, names=names, o=o,
                Xtr=vectorize(tr["text"], vec, scaler, o), Xte=vectorize(te["text"], vec, scaler, o))


def compute_metrics(y, pred, score):
    return {"Accuracy": accuracy_score(y, pred), "Precision": precision_score(y, pred, zero_division=0),
            "Recall": recall_score(y, pred), "F1": f1_score(y, pred),
            "ROC-AUC": roc_auc_score(y, score), "Avg Precision": average_precision_score(y, score),
            "MCC": matthews_corrcoef(y, pred)}


def fit_eval(prep, name, alpha):
    t0 = time.time()
    model = get_model(name, alpha).fit(prep["Xtr"], prep["tr"]["y"])
    ft = time.time() - t0
    score = get_scores(model, prep["Xte"])
    pred = model.predict(prep["Xte"])
    return dict(model=model, score=score, pred=pred, fit_time=ft,
                m=compute_metrics(prep["te"]["y"], pred, score))


def word_weights(model, names):
    """Per-feature evidence for spam: log-prob ratio (NB) or coefficient (linear)."""
    if hasattr(model, "feature_log_prob_") and model.feature_log_prob_.shape[0] == 2:
        return model.feature_log_prob_[1] - model.feature_log_prob_[0]
    if hasattr(model, "coef_"):
        return model.coef_[0]
    return None


# ----------------------------------------------------------------------------
# 4. PLOTTING HELPERS
# ----------------------------------------------------------------------------
def plot_cm(cm, ax):
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=14)
    ax.set_xticks([0, 1], ["Ham", "Spam"]); ax.set_yticks([0, 1], ["Ham", "Spam"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title("Confusion Matrix")


def plot_curves(y, score):
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    fpr, tpr, _ = roc_curve(y, score)
    ax[0].plot(fpr, tpr, lw=2); ax[0].plot([0, 1], [0, 1], "--", c="grey")
    ax[0].set(title=f"ROC (AUC={roc_auc_score(y, score):.3f})", xlabel="FPR", ylabel="TPR")
    p, r, _ = precision_recall_curve(y, score)
    ax[1].plot(r, p, lw=2, c="darkorange"); ax[1].set(title="Precision-Recall", xlabel="Recall", ylabel="Precision")
    fig.tight_layout(); return fig


# ----------------------------------------------------------------------------
# 5. SIDEBAR - GLOBAL CONFIGURATION
# ----------------------------------------------------------------------------
st.sidebar.title("📩 SMS Spam Detector")
page = st.sidebar.radio("Navigate", [
    "1. Problem Framing (Part A)", "2. Data Assessment (Part B)", "3. Preprocessing (Part C)",
    "4. Train & Evaluate (Part D)", "5. Model Comparison", "6. Live Prediction",
    "7. Batch Prediction & Export"])
st.sidebar.markdown("---")
st.sidebar.subheader("Dataset")
src = st.sidebar.selectbox("Source", ["Built-in demo data", "Upload UCI / CSV file"])
dedupe = st.sidebar.checkbox("Drop duplicate messages", value=True)
if src == "Upload UCI / CSV file":
    up = st.sidebar.file_uploader("SMSSpamCollection / spam.csv", type=["txt", "tsv", "csv", ""])
    data_raw = parse_dataset(up.getvalue()) if up else None
    if data_raw is None:
        st.sidebar.info("Upload the file – using demo data meanwhile.")
        data_raw = make_demo_dataset()
else:
    data_raw = make_demo_dataset()
data = data_raw.drop_duplicates(subset="text").reset_index(drop=True) if dedupe else data_raw

with st.sidebar.expander("Preprocessing options", expanded=False):
    opt = dict(lower=st.checkbox("Lower-case", True), tokens=st.checkbox("Replace URL/£/phone/number tokens", True),
               punct=st.checkbox("Remove punctuation", True), stop=st.checkbox("Remove stop-words", True),
               stem=st.checkbox("Stemming", False))
with st.sidebar.expander("Vectorisation & split", expanded=False):
    opt["vec"] = st.selectbox("Vectoriser", ["Bag-of-Words (Count)", "TF-IDF"])
    opt["ngram"] = st.slider("Max n-gram", 1, 3, 2)
    opt["maxf"] = st.select_slider("Max features", [500, 1000, 2000, 5000, 10000], 5000)
    opt["mindf"] = st.slider("Min document freq", 1, 5, 1)
    opt["meta"] = st.checkbox("Add handcrafted features (length, digits, caps ...)", False)
    opt["test"] = st.slider("Test size", 0.1, 0.4, 0.2, 0.05)
    opt["seed"] = st.number_input("Random seed", 0, 9999, 42)
with st.sidebar.expander("Model", expanded=True):
    model_name = st.selectbox("Algorithm", MODELS)
    alpha = st.slider("Smoothing α (NB) / 1/C (LR, SVM)", 0.01, 5.0, 1.0, 0.01)
st.sidebar.caption(f"Messages in use: **{len(data):,}**")

# ----------------------------------------------------------------------------
# PAGE 1 - PART A
# ----------------------------------------------------------------------------
if page.startswith("1"):
    st.title("Part A – Framing the SMS Spam Detection Problem")
    st.caption("Domain: Text Mining · Dataset: UCI SMS Spam Collection · Student: DARSHAN M S (P26E03DE009)")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Why is this supervised text classification?")
        st.markdown("""
- **Supervised** – every message in the dataset carries a *known label* (`ham` / `spam`), so the
  algorithm learns a mapping **f(message) → label** from labelled examples.
- **Classification** – the output is a *discrete category*, not a continuous number.
- **Text** – the input is unstructured natural language that must be converted to numeric features
  (tokenisation → vectorisation) before a classifier can use it.
- **Binary** – exactly two target classes, which allows precision/recall/ROC style evaluation.
- **Business goal** – the provider filters unwanted SMS *before* they reach users, so a false
  positive (blocking a real message) is usually costlier than a missed spam.""")
    with c2:
        st.subheader("Target classes")
        st.table(pd.DataFrame({"Class": ["ham (0)", "spam (1)"],
                               "Meaning": ["Legitimate message – deliver", "Unwanted / promotional / fraud – block"],
                               "Example": ["Ok see you at 5pm", "WINNER!! Claim your £500 prize now"]}))
        vc = data["label"].value_counts()
        st.metric("Messages", f"{len(data):,}")
        st.metric("Spam share", f"{vc.get('spam', 0) / len(data):.1%}")
    st.subheader("Pipeline")
    st.code("Raw SMS → Cleaning → Tokenisation → Vectorisation (BoW / TF-IDF) → Naive Bayes → Spam / Ham\n"
            "                                                     ↑ labelled training data", language="text")
    st.info("Use the sidebar to move through Parts B–D.")

# ----------------------------------------------------------------------------
# PAGE 2 - PART B
# ----------------------------------------------------------------------------
elif page.startswith("2"):
    st.title("Part B – Assess & Prepare the Data")
    raw = data_raw.copy()
    raw["chars"] = raw["text"].str.len(); raw["words"] = raw["text"].str.split().str.len()
    raw["punct"] = raw["text"].apply(lambda t: sum(c in string.punctuation for c in t))
    raw["digits"] = raw["text"].str.count(r"\d")
    raw["special"] = raw["text"].apply(lambda t: sum((not c.isalnum()) and (not c.isspace()) and c not in string.punctuation for c in t))
    raw["upper"] = raw["text"].apply(lambda t: sum(c.isupper() for c in t) / (len(t) or 1))
    dups = raw.duplicated(subset="text").sum()
    a, b, c, d = st.columns(4)
    a.metric("Total messages", f"{len(raw):,}"); b.metric("Duplicate messages", f"{dups:,}")
    c.metric("Avg length (chars)", f"{raw['chars'].mean():.1f}"); d.metric("Missing values", int(raw.isna().sum().sum()))
    t1, t2, t3, t4, t5 = st.tabs(["Class distribution", "Duplicates", "Text length", "Punctuation & special chars", "Raw data"])
    with t1:
        vc = raw["label"].value_counts()
        fig, ax = plt.subplots(1, 2, figsize=(8, 3.3))
        ax[0].bar(vc.index, vc.values, color=["#2ca02c", "#d62728"][: len(vc)]); ax[0].set_title("Counts")
        ax[1].pie(vc.values, labels=vc.index, autopct="%1.1f%%", colors=["#2ca02c", "#d62728"]); ax[1].set_title("Share")
        st.pyplot(fig)
        st.warning(f"Imbalance ratio ham:spam = {vc.get('ham', 0) / max(vc.get('spam', 1), 1):.1f} : 1 → prefer "
                   "Precision/Recall/F1 over plain accuracy.")
    with t2:
        st.write(f"**{dups}** exact duplicate rows ({dups / len(raw):.1%}).")
        dd = raw[raw.duplicated(subset="text", keep=False)]
        st.write(dd.groupby("label").size().rename("rows involved in duplication"))
        top = raw["text"].value_counts().head(10).rename_axis("message").reset_index(name="count")
        st.dataframe(top)
        st.caption("Duplicates can leak between train/test and inflate scores – toggle 'Drop duplicate messages' in the sidebar.")
    with t3:
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
        for lab, col in [("ham", "#2ca02c"), ("spam", "#d62728")]:
            ax[0].hist(raw[raw.label == lab]["chars"], bins=30, alpha=.6, label=lab, color=col)
            ax[1].hist(raw[raw.label == lab]["words"], bins=25, alpha=.6, label=lab, color=col)
        ax[0].set(title="Characters per SMS"); ax[1].set(title="Words per SMS"); ax[0].legend()
        st.pyplot(fig)
        st.dataframe(raw.groupby("label")[["chars", "words"]].describe().T)
    with t4:
        st.dataframe(raw.groupby("label")[["punct", "digits", "special", "upper"]].mean().rename(
            columns={"punct": "punctuation / msg", "digits": "digits / msg", "special": "non-ASCII symbols / msg", "upper": "uppercase ratio"}))
        pc = {lab: pd.Series([c for t in raw[raw.label == lab]["text"] for c in t if c in string.punctuation]).value_counts().head(10)
              for lab in ("ham", "spam")}
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
        for i, lab in enumerate(("ham", "spam")):
            pc[lab].plot.bar(ax=ax[i], color=["#2ca02c", "#d62728"][i]); ax[i].set_title(f"Top punctuation – {lab}")
        fig.tight_layout(); st.pyplot(fig)
        st.caption("Spam typically has more digits, capital letters, '!' and currency symbols.")
    with t5:
        st.dataframe(raw.head(200))

# ----------------------------------------------------------------------------
# PAGE 3 - PART C
# ----------------------------------------------------------------------------
elif page.startswith("3"):
    st.title("Part C – Role of Text Preprocessing")
    st.markdown("""
**Why can't raw text go directly into a classifier?**
1. Classical classifiers (Naive Bayes, SVM, Logistic Regression) need **fixed-length numeric vectors**, not strings.
2. Raw text is **noisy** – case, punctuation, numbers, URLs and slang create thousands of near-duplicate tokens
   (`FREE`, `free`, `Free!!`), inflating dimensionality and diluting statistics.
3. Words must be **tokenised** and mapped to a **vocabulary** so that each message becomes a sparse count/TF-IDF vector.
4. Preprocessing injects **domain knowledge** (e.g. all URLs → `urltoken`) and improves generalisation, while
   reducing memory and training time.""")
    msg = st.text_area("Try a message", "WINNER!! Claim your £1000 prize NOW at www.win-big.com or call 09061701461 !!!")
    steps = clean_steps(msg, opt)
    for i, (n, t) in enumerate(steps):
        st.markdown(f"**{i}. {n}**"); st.code(t or "(empty)", language="text")
    st.subheader("Tokenisation → vectorisation of this message")
    toks = steps[-1][1].split()
    st.write("Tokens:", toks)
    st.dataframe(pd.Series(toks).value_counts().rename_axis("token").reset_index(name="count"))
    st.subheader("Vocabulary effect on the dataset")
    sample = data["text"].head(3000)
    raw_v = CountVectorizer().fit(sample).vocabulary_
    cln_v = CountVectorizer().fit([clean_text(t, opt) for t in sample]).vocabulary_
    c1, c2, c3 = st.columns(3)
    c1.metric("Vocabulary – raw", f"{len(raw_v):,}"); c2.metric("Vocabulary – cleaned", f"{len(cln_v):,}")
    c3.metric("Reduction", f"{1 - len(cln_v) / max(len(raw_v), 1):.1%}")

# ----------------------------------------------------------------------------
# PAGE 4 - PART D
# ----------------------------------------------------------------------------
elif page.startswith("4"):
    st.title("Part D – Implement & Interpret")
    st.write(f"Algorithm: **{model_name}** · Vectoriser: **{opt['vec']}** · n-gram (1,{opt['ngram']}) · "
             f"handcrafted features: **{opt['meta']}**")
    if st.button("🚀 Train model", type="primary"):
        with st.spinner("Training ..."):
            prep = prepare(data, opt)
            res = fit_eval(prep, model_name, alpha)
            cv = cross_val_score(get_model(model_name, alpha), prep["Xtr"], prep["tr"]["y"],
                                 cv=StratifiedKFold(5, shuffle=True, random_state=int(opt["seed"])), scoring="f1")
            st.session_state.update(prep=prep, res=res, cv=cv, name=model_name, alpha=alpha)
    if "res" not in st.session_state:
        st.info("Click **Train model** to begin."); st.stop()
    prep, res, cv = st.session_state["prep"], st.session_state["res"], st.session_state["cv"]
    y = prep["te"]["y"].values
    st.subheader("Decision threshold")
    thr = st.slider("Classify as spam if P(spam) ≥", 0.05, 0.95, 0.50, 0.05)
    pred = (res["score"] >= thr).astype(int)
    m = compute_metrics(y, pred, res["score"])
    cols = st.columns(7)
    for col, (k, v) in zip(cols, m.items()):
        col.metric(k, f"{v:.3f}")
    t1, t2, t3, t4 = st.tabs(["Confusion matrix & report", "ROC / PR curves", "Top spam & ham words", "Errors & cross-validation"])
    with t1:
        cm = confusion_matrix(y, pred)
        c1, c2 = st.columns([1, 1.3])
        fig, ax = plt.subplots(figsize=(3.6, 3.4)); plot_cm(cm, ax); c1.pyplot(fig)
        c2.text(classification_report(y, pred, target_names=["ham", "spam"], digits=3))
        tn, fp, fn, tp = cm.ravel()
        st.markdown(f"**Interpretation:** {fp} legitimate messages wrongly blocked (false positives) and "
                    f"{fn} spam messages reached users (false negatives). Raising the threshold lowers false "
                    "positives at the cost of recall.")
    with t2:
        st.pyplot(plot_curves(y, res["score"]))
    with t3:
        w = word_weights(res["model"], prep["names"])
        if w is None:
            st.info("This model does not expose word weights.")
        else:
            k = st.slider("Top-N", 5, 30, 15)
            order = np.argsort(w); names = np.array(prep["names"])
            fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
            ax[0].barh(names[order[::-1][:k]][::-1], w[order[::-1][:k]][::-1], color="#d62728"); ax[0].set_title("Most spam-indicative")
            ax[1].barh(names[order[:k]], w[order[:k]], color="#2ca02c"); ax[1].set_title("Most ham-indicative")
            fig.tight_layout(); st.pyplot(fig)
    with t4:
        st.write(f"**5-fold CV F1 (train set):** {cv.mean():.4f} ± {cv.std():.4f}  ·  fit time {res['fit_time'] * 1000:.1f} ms")
        te = prep["te"].copy(); te["P(spam)"] = res["score"].round(3); te["pred"] = np.where(pred == 1, "spam", "ham")
        err = te[te["label"] != te["pred"]][["label", "pred", "P(spam)", "text"]]
        st.write(f"Misclassified test messages: **{len(err)}**"); st.dataframe(err)

# ----------------------------------------------------------------------------
# PAGE 5 - MODEL COMPARISON
# ----------------------------------------------------------------------------
elif page.startswith("5"):
    st.title("Model Comparison")
    st.caption("All models use the same split and features configured in the sidebar.")
    if st.button("Run comparison", type="primary"):
        prep = prepare(data, opt); rows = {}; allres = {}
        bar = st.progress(0.0)
        for i, nm in enumerate(MODELS):
            r = fit_eval(prep, nm, alpha); allres[nm] = r
            rows[nm] = {**r["m"], "Fit time (ms)": r["fit_time"] * 1000}; bar.progress((i + 1) / len(MODELS))
        st.session_state["cmp"] = (pd.DataFrame(rows).T, allres, prep["te"]["y"].values)
    if "cmp" in st.session_state:
        tbl, allres, y = st.session_state["cmp"]
        st.dataframe(tbl.style.format("{:.4f}").highlight_max(axis=0, color="#cdeccd", subset=tbl.columns[:-1]))
        fig, ax = plt.subplots(figsize=(9, 3.6)); tbl[["Precision", "Recall", "F1"]].plot.bar(ax=ax, rot=15)
        ax.set_ylim(0.5, 1.02); ax.set_title("Precision / Recall / F1"); fig.tight_layout(); st.pyplot(fig)
        fig, ax = plt.subplots(figsize=(5.5, 4))
        for nm, r in allres.items():
            f, t, _ = roc_curve(y, r["score"]); ax.plot(f, t, label=nm)
        ax.plot([0, 1], [0, 1], "--", c="grey"); ax.legend(fontsize=7); ax.set_title("ROC comparison"); st.pyplot(fig)
        st.success(f"Best F1: **{tbl['F1'].idxmax()}** ({tbl['F1'].max():.4f})")

# ----------------------------------------------------------------------------
# PAGE 6 - LIVE PREDICTION
# ----------------------------------------------------------------------------
elif page.startswith("6"):
    st.title("Live Spam Prediction")
    if "res" not in st.session_state:
        st.info("Train a model first on page 4."); st.stop()
    prep, res = st.session_state["prep"], st.session_state["res"]
    examples = {"— choose an example —": "", "Prize scam": "Congratulations! You won a £1000 cash prize. Call 09061701461 now to claim!",
                "Friend": "Hey, are you coming to the library at 5pm?", "Phishing": "URGENT! Verify your bank account at http://bank-verify.com/login",
                "Class reminder": "Meeting moved to 9am, please bring the report"}
    ex = st.selectbox("Examples", list(examples))
    text = st.text_area("Enter an SMS", examples[ex], height=110)
    if st.button("Classify", type="primary") and text.strip():
        X = vectorize([text], prep["vec"], prep["scaler"], prep["o"])
        p = float(get_scores(res["model"], X)[0]); is_spam = p >= 0.5
        box = "spam-box" if is_spam else "ham-box"
        st.markdown(f"<div class='{box}'><h3>{'🚫 SPAM' if is_spam else '✅ HAM (legitimate)'}</h3>"
                    f"P(spam) = <b>{p:.1%}</b></div>", unsafe_allow_html=True)
        st.progress(min(max(p, 0.0), 1.0))
        w = word_weights(res["model"], prep["names"])
        if w is not None:
            idx = X.nonzero()[1]; names = np.array(prep["names"])
            ex_df = pd.DataFrame({"feature": names[idx], "evidence (+spam / –ham)": w[idx]}).sort_values(
                "evidence (+spam / –ham)", ascending=False)
            st.subheader("Why? – feature evidence"); st.dataframe(ex_df)
        c1, c2 = st.columns(2)
        c1.write("**Cleaned text**"); c1.code(clean_text(text, prep["o"]) or "(empty)")
        c2.write("**Handcrafted statistics**"); c2.dataframe(meta_features([text]).T.rename(columns={0: "value"}))

# ----------------------------------------------------------------------------
# PAGE 7 - BATCH PREDICTION & EXPORT
# ----------------------------------------------------------------------------
else:
    st.title("Batch Prediction & Export")
    if "res" not in st.session_state:
        st.info("Train a model first on page 4."); st.stop()
    prep, res = st.session_state["prep"], st.session_state["res"]
    f = st.file_uploader("Upload .txt (one SMS per line) or .csv (column 'text' / 'message')", type=["txt", "csv"])
    if f:
        if f.name.endswith(".csv"):
            d = pd.read_csv(f); col = next((c for c in d.columns if c.lower() in ("text", "message", "sms", "v2")), d.columns[0])
            msgs = d[col].astype(str).tolist()
        else:
            msgs = [l.strip() for l in f.getvalue().decode("utf-8", "ignore").splitlines() if l.strip()]
        X = vectorize(msgs, prep["vec"], prep["scaler"], prep["o"]); s = get_scores(res["model"], X)
        out = pd.DataFrame({"message": msgs, "P(spam)": s.round(4), "prediction": np.where(s >= .5, "spam", "ham")})
        c1, c2 = st.columns(2); c1.metric("Messages", len(out)); c2.metric("Flagged as spam", int((out.prediction == "spam").sum()))
        st.dataframe(out)
        st.download_button("⬇ Download predictions (CSV)", out.to_csv(index=False).encode(), "spam_predictions.csv", "text/csv")
    st.subheader("Export trained model")
    blob = pickle.dumps({"model": res["model"], "vectorizer": prep["vec"], "scaler": prep["scaler"], "options": prep["o"]})
    st.download_button("⬇ Download model (.pkl)", blob, "sms_spam_model.pkl")
    st.caption("Load later with pickle and call vectorize(...) + model.predict(...).")
