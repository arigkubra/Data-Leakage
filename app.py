# app.py
import streamlit as st
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, KFold, TimeSeriesSplit, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score
from sklearn.base import BaseEstimator, TransformerMixin

st.set_page_config(page_title="Interactive Data Leakage", page_icon="🧪", layout="wide")

# ----------------------------
# Helper classes and functions
# ----------------------------

class TargetLeakageAdder(BaseEstimator, TransformerMixin):
    """
    Artificial target leakage: adds a column to X that is highly correlated with y.
    (In real life, this resembles leaking future/label information into the model.)
    """
    def __init__(self, strength=0.8, noise=0.1, random_state=42):
        self.strength = strength
        self.noise = noise
        self.random_state = random_state

    def fit(self, X, y=None):
        return self

    def transform(self, X, y=None):
        rng = np.random.RandomState(self.random_state)
        if y is None:
            # If y is missing, don't add anything
            return X
        leak_feature = self.strength * y + self.noise * rng.randn(len(y))
        if isinstance(X, pd.DataFrame):
            X_out = X.copy()
            X_out["leaky_feature"] = leak_feature
            return X_out
        else:
            X_out = np.column_stack([X, leak_feature])
            return X_out


def generate_data(n_samples=1500, n_features=12, class_sep=1.2, flip_y=0.02, random_state=42):
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=6,
        n_redundant=2,
        n_repeated=0,
        n_clusters_per_class=2,
        class_sep=class_sep,
        flip_y=flip_y,
        random_state=random_state,
    )
    cols = [f"f{i}" for i in range(n_features)]
    X = pd.DataFrame(X, columns=cols)
    y = pd.Series(y, name="target")
    return X, y


def get_scorer_name(metric):
    return "roc_auc" if metric == "ROC AUC" else "accuracy"


def evaluate_model_cv(model, X, y, cv, scorer="roc_auc"):
    return cross_val_score(model, X, y, cv=cv, scoring=scorer, n_jobs=None)


def fit_eval_holdout(model, X_train, X_test, y_train, y_test, metric="ROC AUC"):
    model.fit(X_train, y_train)
    proba_supported = hasattr(model, "predict_proba")
    if metric == "ROC AUC":
        if proba_supported:
            y_pred = model.predict_proba(X_test)[:, 1]
        else:
            # For AUC, use decision_function if available
            if hasattr(model, "decision_function"):
                y_pred = model.decision_function(X_test)
            else:
                # Last resort, use class predictions
                y_pred = model.predict(X_test)
        score = roc_auc_score(y_test, y_pred)
        return score
    else:
        return model.score(X_test, y_test)


def leakage_summary():
    st.markdown("### What Is Data Leakage?")
    st.write(
        "Data leakage is when information that would not be available at prediction time leaks into the model during training. "
        "This artificially inflates training/validation scores and typically results in a significant performance drop in production."
    )
    st.markdown("#### Common Leakage Types")
    st.write(
        "Temporal leakage (future information), features carrying target information (e.g., columns derived from labels), "
        "doing scaling/feature engineering on the entire dataset before train-test split, "
        "cross-validation leakage (transformers fitted outside fold boundaries), and improper target encoding."
    )
    st.markdown("#### Symptoms and Effects")
    st.write(
        "If CV/validation scores are unusually high while production scores are much lower, suspect leakage. "
        "Another red flag is very simple models performing extraordinarily well."
    )
    st.markdown("#### Prevention Principles")
    st.write(
        "Use proper dataset splits (time-based split for temporal problems), fit all transformations only on the training set "
        "and apply transform on validation/test, use pipelines, fit target encoding within each fold, "
        "and validate features with domain/business rules."
    )


def interactive_simulation():
    st.markdown("### Interactive Leakage Simulation")

    with st.sidebar:
        st.markdown("#### Simulation Settings")
        n_samples = st.slider("Number of samples", 800, 6000, 2000, 200)
        class_sep = st.slider("Class separation (class_sep)", 0.5, 2.5, 1.2, 0.1)
        cv_folds = st.slider("Number of CV folds", 3, 10, 5, 1)
        metric = st.selectbox("Metric", ["ROC AUC", "Accuracy"])

        st.markdown("#### Leakage Options")
        leak_scale = st.checkbox("Fit scaler on the entire data (leaky scaling)", value=False)
        leak_target_feat = st.checkbox("Add a target-derived 'leaky' feature", value=False)
        time_series_mode = st.checkbox("Time series mode (ordered split)", value=False)

        st.markdown("#### Model")
        C = st.slider("LogisticRegression C", 0.01, 10.0, 1.0, 0.01)
        max_iter = st.slider("max_iter", 100, 2000, 500, 50)
        random_state = 42

    X, y = generate_data(n_samples=n_samples, class_sep=class_sep, random_state=42)

    # Simulated time order (for time series mode)
    if time_series_mode:
        # Use sorted index as a simple time proxy
        X = X.sort_index().reset_index(drop=True)
        y = y.loc[X.index].reset_index(drop=True)

    # Add leaky feature if selected
    if leak_target_feat:
        X_leaky = TargetLeakageAdder(strength=0.9, noise=0.05, random_state=42).transform(X.copy(), y)
    else:
        X_leaky = X.copy()

    # Split: ordered in time series mode, random otherwise
    if time_series_mode:
        split_point = int(0.8 * len(X_leaky))
        X_train, X_test = X_leaky.iloc[:split_point], X_leaky.iloc[split_point:]
        y_train, y_test = y.iloc[:split_point], y.iloc[split_point:]
        cv = TimeSeriesSplit(n_splits=cv_folds)
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X_leaky, y, test_size=0.2, random_state=42, stratify=y
        )
        cv = KFold(n_splits=cv_folds, shuffle=True, random_state=42)

    # Base model
    base_clf = LogisticRegression(C=C, max_iter=max_iter, solver="lbfgs")

    # Correct pipeline (fit scaler only on train within CV)
    pipeline_correct = Pipeline([
        ("scaler", StandardScaler(with_mean=False) if hasattr(X_train, "sparse") else StandardScaler()),
        ("clf", base_clf),
    ])

    # Leaky scaling option: fit scaler on full data (this is leakage)
    if leak_scale:
        scaler_global = StandardScaler()
        scaler_global.fit(pd.concat([X_train, X_test], axis=0))
        X_train_leaky = scaler_global.transform(X_train)
        X_test_leaky = scaler_global.transform(X_test)

        model_leaky = LogisticRegression(C=C, max_iter=max_iter, solver="lbfgs")
        # Cause CV leakage too by passing globally scaled full data into CV
        X_full = pd.concat([X_train, X_test], axis=0)
        y_full = pd.concat([y_train, y_test], axis=0)
        X_full_scaled = scaler_global.transform(X_full)
        # Note: This violates fold boundaries and simulates a typical CV leakage
        cv_scores_leaky = cross_val_score(model_leaky, X_full_scaled, y_full, cv=cv, scoring=get_scorer_name(metric))
        # Holdout
        model_leaky.fit(X_train_leaky, y_train)
        holdout_leaky = fit_eval_holdout(model_leaky, X_train_leaky, X_test_leaky, y_train, y_test, metric=metric)
    else:
        # Proper CV via pipeline (no leakage)
        cv_scores_leaky = evaluate_model_cv(pipeline_correct, X_train, y_train, cv=cv, scorer=get_scorer_name(metric))
        holdout_leaky = fit_eval_holdout(pipeline_correct, X_train, X_test, y_train, y_test, metric=metric)

    # For comparison: the "correct" evaluation
    cv_scores_correct = evaluate_model_cv(pipeline_correct, X_train, y_train, cv=cv, scorer=get_scorer_name(metric))
    holdout_correct = fit_eval_holdout(pipeline_correct, X_train, X_test, y_train, y_test, metric=metric)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### CV Results")
        st.write(f"Correct setup {metric}: {cv_scores_correct.mean():.3f} ± {cv_scores_correct.std():.3f}")
        st.write(f"Selected scenario {metric}: {cv_scores_leaky.mean():.3f} ± {cv_scores_leaky.std():.3f}")
    with col2:
        st.markdown("#### Holdout Test Results")
        st.write(f"Correct setup {metric}: {holdout_correct:.3f}")
        st.write(f"Selected scenario {metric}: {holdout_leaky:.3f}")

    st.markdown("#### Notes")
    if leak_scale or leak_target_feat:
        st.info(
            "With leakage options enabled, CV scores can become unusually high, but this may not be realistic on holdout/production-like tests."
        )
    else:
        st.success(
            "With leakage disabled, CV and holdout results are typically more consistent. "
            "This is a good sign of a sound evaluation setup."
        )

    with st.expander("Data and Options Used"):
        st.write("X shape:", X_leaky.shape, " | y distribution:", y.value_counts(normalize=True).to_dict())
        st.write(
            f"Options -> leaky scaling: {leak_scale}, leaky feature: {leak_target_feat}, "
            f"time series mode: {time_series_mode}, folds: {cv_folds}"
        )


def mini_quiz():
    st.markdown("### Mini Quiz: Spot the Leakage")
    if "quiz_score" not in st.session_state:
        st.session_state.quiz_score = 0
        st.session_state.quiz_submitted = False

    q1 = st.radio(
        "1) Which situation is most prone to data leakage?",
        [
            "After train-test split, fit the scaler only on train and transform test.",
            "Add a feature to the set that won’t exist in production and is highly correlated with the label.",
            "Use ordered split for a time series problem.",
        ],
        index=0,
        key="q1",
    )
    q2 = st.radio(
        "2) What is the safest way to apply target encoding?",
        [
            "Compute target encoding on the entire dataset and then do CV.",
            "Within each fold, fit target encoding using only that fold’s training data.",
            "Include test labels in the encoding to reduce leakage.",
        ],
        index=0,
        key="q2",
    )
    q3 = st.radio(
        "3) Which of the following could be a sign of leakage?",
        [
            "CV and holdout scores are consistent with each other.",
            "A simple model shows surprisingly high CV scores but poor production performance.",
            "Increasing model complexity yields small, incremental improvements.",
        ],
        index=0,
        key="q3",
    )

    if st.button("Evaluate Answers"):
        score = 0
        if q1 == "Add a feature to the set that won’t exist in production and is highly correlated with the label.":
            score += 1
        if q2 == "Within each fold, fit target encoding using only that fold’s training data.":
            score += 1
        if q3 == "A simple model shows surprisingly high CV scores but poor production performance.":
            score += 1
        st.session_state.quiz_score = score
        st.session_state.quiz_submitted = True

    if st.session_state.get("quiz_submitted", False):
        st.markdown(f"Your score: {st.session_state.quiz_score} / 3")
        if st.session_state.quiz_score == 3:
            st.success("Great! You have a solid grasp of leakage pitfalls.")
        else:
            st.info("You may have missed a few points. Review the summary and simulation above and try again.")


# ----------------------------
# UI
# ----------------------------
st.title("🧪 Data Leakage – Interactive App")

tabs = st.tabs(["Summary", "Simulation", "Mini Quiz"])
with tabs[0]:
    leakage_summary()
with tabs[1]:
    interactive_simulation()
with tabs[2]:
    mini_quiz()

st.caption("Note: This app includes a simplified, educational simulation. Real projects and business rules can be more complex.")