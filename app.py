import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

APP_DIR = Path(__file__).resolve().parent
MODEL_FILE = APP_DIR / "fraud_model.joblib"
CONFIG_FILE = APP_DIR / "config.json"
SAMPLE_FILE = APP_DIR / "sample_transactions.csv"

# column order the model was trained on (Kaggle creditcard.csv minus Class)
DEFAULT_FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]

# thresholds we try when looking for the cheapest one
THRESHOLD_GRID = np.round(np.arange(0.01, 1.00, 0.01), 2)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def total_cost(y_true, scores, threshold, missed_fraud_cost, review_cost):
    """Money lost at a given threshold.

    A fraud we let through costs `missed_fraud_cost`.
    Every transaction we flag that turns out to be fine costs `review_cost`
    (someone had to look at it for nothing).
    """
    flagged = scores >= threshold
    missed = int(((~flagged) & (y_true == 1)).sum())
    false_alarms = int((flagged & (y_true == 0)).sum())
    return missed * missed_fraud_cost + false_alarms * review_cost


@st.cache_resource
def load_model(path, mtime):
    # mtime is only here so the cache gets busted when the file is replaced
    return joblib.load(path)


def load_config():
    if CONFIG_FILE.exists():
        return json.loads(CONFIG_FILE.read_text())
    return {"threshold": 0.07, "features": DEFAULT_FEATURES}


def load_sample():
    if SAMPLE_FILE.exists():
        return pd.read_csv(SAMPLE_FILE)
    return None


def train_and_save(csv_path):
    """Rebuild the Day 2 model from scratch and write the three files.

    Split 60/20/20 (train/val/test), scale Time and Amount, fit a
    class-weighted random forest, then pick the threshold on the validation
    set that minimises cost with 100 EUR per missed fraud, 5 EUR per review.
    """
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    data = pd.read_csv(csv_path)
    X = data.drop(columns="Class")
    y = data["Class"]

    X_rest, X_test, y_rest, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_rest, y_rest, test_size=0.25, stratify=y_rest, random_state=42
    )

    # V1..V28 are already PCA-scaled, only Time and Amount need it
    preprocess = ColumnTransformer(
        [("scale", StandardScaler(), ["Time", "Amount"])],
        remainder="passthrough",
    )
    forest = RandomForestClassifier(
        n_estimators=100,
        max_samples=0.3,                    # keeps training around a minute
        class_weight="balanced_subsample",  # fraud is only ~0.17% of rows
        n_jobs=-1,
        random_state=42,
    )
    model = Pipeline([("pre", preprocess), ("clf", forest)])
    model.fit(X_train, y_train)

    val_scores = model.predict_proba(X_val)[:, 1]
    costs = [total_cost(y_val.values, val_scores, t, 100, 5) for t in THRESHOLD_GRID]
    best_threshold = float(THRESHOLD_GRID[int(np.argmin(costs))])

    joblib.dump(model, MODEL_FILE)
    CONFIG_FILE.write_text(json.dumps({
        "threshold": best_threshold,
        "features": X_train.columns.tolist(),
    }))

    # 5 frauds + 5 normal ones from the test set for the demo dropdown
    sample = pd.concat([X_test[y_test == 1].head(5), X_test[y_test == 0].head(5)])
    sample.to_csv(SAMPLE_FILE, index=False)

    return best_threshold


# ---------------------------------------------------------------------------
# page sections
# ---------------------------------------------------------------------------

def show_training_screen():
    st.warning(
        f"No model found at `{MODEL_FILE}`. Copy `fraud_model.joblib` and "
        "`config.json` into this folder, or train a new one below."
    )
    csv_path = st.text_input("Path to creditcard.csv", str(APP_DIR / "creditcard.csv"))

    if st.button("Train model now (takes about a minute)"):
        if not Path(csv_path).exists():
            st.error(f"Can't find {csv_path}")
            return
        with st.spinner("Training..."):
            t = train_and_save(csv_path)
        st.success(f"Model saved. Best threshold on validation: {t}")
        st.rerun()


def single_transaction_tab(model, features, threshold, sample):
    st.caption(
        "The V1-V28 values carry almost all of the fraud signal. Changing only "
        "Amount and Time on a fraud row will still get it flagged."
    )

    # -1 = blank transaction (all V = 0, i.e. a perfectly average one)
    choices = [-1] + (list(range(len(sample))) if sample is not None else [])

    def describe(i):
        if i == -1:
            return "Blank transaction (all V = 0)"
        label = f"Row {i}  -  Amount {sample.loc[i, 'Amount']:.2f}"
        if "Class" in sample.columns:
            label += "  -  known FRAUD" if sample.loc[i, "Class"] == 1 else "  -  known normal"
        return label

    row = st.selectbox("Start from", choices, format_func=describe)
    if row == -1:
        base = pd.Series(0.0, index=features)
    else:
        base = sample.loc[row, features].astype(float)

    # widget keys include the row number so the inputs reset when you
    # pick a different sample row
    left, right = st.columns(2)
    amount = left.number_input(
        "Amount (EUR)", 0.0, 30_000.0, float(base["Amount"]), 1.0, key=f"amount_{row}"
    )
    seconds = right.number_input(
        "Time (seconds since first transaction)",
        0.0, 200_000.0, float(base["Time"]), 60.0, key=f"time_{row}",
    )

    v_cols = [c for c in features if c.startswith("V")]
    with st.expander("Edit V1-V28 (anonymised PCA features from the bank)"):
        v_table = st.data_editor(
            base[v_cols].to_frame("value").T, hide_index=True, key=f"v_{row}"
        )

    tx = v_table.iloc[0].to_dict()
    tx["Time"] = seconds
    tx["Amount"] = amount
    X = pd.DataFrame([tx])[features]   # put columns back in training order

    prob = float(model.predict_proba(X)[0, 1])
    flagged = prob >= threshold

    a, b, c = st.columns(3)
    a.metric("Fraud probability", f"{prob:.1%}")
    b.metric("Threshold", f"{threshold:.2f}")
    c.metric("Decision", "FLAG" if flagged else "APPROVE")
    st.progress(min(prob, 1.0))

    if flagged:
        st.error(f"Flag for manual review ({prob:.1%} >= {threshold:.2f})")
    else:
        st.success(f"Approve ({prob:.1%} < {threshold:.2f})")


def batch_tab(model, features, threshold, missed_fraud_cost, review_cost, sample):
    st.write(
        "Upload a CSV with the columns `Time, V1..V28, Amount`. If it also has "
        "a `Class` column (1 = fraud, 0 = normal) you'll get accuracy numbers too."
    )
    uploaded = st.file_uploader("Transactions CSV", type="csv")

    df = None
    if uploaded is not None:
        df = pd.read_csv(uploaded)
    elif sample is not None and st.toggle("Use the 10-row sample file", value=True):
        df = sample.copy()

    if df is None:
        return

    missing = [c for c in features if c not in df.columns]
    if missing:
        st.error(f"These columns are missing from the file: {missing}")
        return

    scores = model.predict_proba(df[features])[:, 1]
    flagged = scores >= threshold
    result = df.assign(fraud_probability=scores.round(4), flagged=flagged)

    a, b, c = st.columns(3)
    a.metric("Transactions", f"{len(result):,}")
    b.metric("Flagged for review", f"{int(flagged.sum()):,}")
    c.metric("Flag rate", f"{flagged.mean():.2%}")

    if "Class" in df.columns:
        show_accuracy(df["Class"].astype(int).values, scores, threshold,
                      missed_fraud_cost, review_cost)

    which = st.radio("Show", ["Flagged only", "All rows"], horizontal=True)
    table = result[result["flagged"]] if which == "Flagged only" else result
    cols = ["Amount", "fraud_probability", "flagged"]
    if "Class" in result.columns:
        cols.append("Class")
    st.dataframe(table.sort_values("fraud_probability", ascending=False)[cols])

    st.download_button(
        "Download scored CSV",
        result.to_csv(index=False),
        "scored_transactions.csv",
        "text/csv",
    )


def show_accuracy(y, scores, threshold, missed_fraud_cost, review_cost):
    pred = scores >= threshold
    st.subheader("How did it do on this file?")

    cols = st.columns(5)
    cols[0].metric("Precision", f"{precision_score(y, pred, zero_division=0):.3f}")
    cols[1].metric("Recall", f"{recall_score(y, pred, zero_division=0):.3f}")
    cols[2].metric("F1", f"{f1_score(y, pred, zero_division=0):.3f}")

    # PR-AUC is undefined if the file is all fraud or all normal
    has_both = 0 < y.sum() < len(y)
    pr_auc = f"{average_precision_score(y, scores):.3f}" if has_both else "n/a"
    cols[3].metric("PR-AUC", pr_auc)

    cost_now = total_cost(y, scores, threshold, missed_fraud_cost, review_cost)
    cols[4].metric("Total cost (EUR)", f"{cost_now:,}")

    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    st.table(pd.DataFrame(
        [[tn, fp], [fn, tp]],
        index=["Actually normal", "Actually fraud"],
        columns=["Predicted normal", "Predicted fraud"],
    ))

    curve = pd.DataFrame({
        "threshold": THRESHOLD_GRID,
        "cost (EUR)": [total_cost(y, scores, t, missed_fraud_cost, review_cost)
                       for t in THRESHOLD_GRID],
    })
    cheapest = curve.loc[curve["cost (EUR)"].idxmin()]
    st.caption(
        f"Cheapest threshold for this file: **{cheapest['threshold']:.2f}** "
        f"({int(cheapest['cost (EUR)']):,} EUR)"
    )
    st.line_chart(curve, x="threshold", y="cost (EUR)")


def model_info_tab(model, features, cfg):
    forest = model[-1]

    if hasattr(forest, "feature_importances_"):
        # the ColumnTransformer outputs Time, Amount first, then the
        # passthrough columns in their original order
        names = ["Time", "Amount"] + [f for f in features if f not in ("Time", "Amount")]
        importance = pd.Series(forest.feature_importances_, index=names)
        st.subheader("Top 10 features the model leans on")
        st.bar_chart(importance.sort_values(ascending=False).head(10))

    wanted = ("n_estimators", "max_depth", "min_samples_leaf", "max_samples", "class_weight")
    params = {k: str(v) for k, v in forest.get_params().items() if k in wanted}

    st.subheader("Settings")
    st.json({"threshold": cfg["threshold"], "n_features": len(features), "params": params})
    st.caption(
        "Workshop test set (never used for tuning): PR-AUC 0.84. At threshold "
        "0.07 it caught 85 of 98 frauds with 36 false alarms out of 56,864 "
        "normal transactions."
    )


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    st.set_page_config(page_title="Fraud checker", page_icon="💳", layout="wide")
    st.title("Credit card fraud checker")
    st.caption(
        "Random forest trained on 284,807 European card transactions (492 of "
        "them fraud). The score is the model's fraud probability; the threshold "
        "decides what gets sent for manual review."
    )

    if not MODEL_FILE.exists():
        show_training_screen()
        return

    cfg = load_config()
    features = cfg["features"]

    try:
        model = load_model(str(MODEL_FILE), MODEL_FILE.stat().st_mtime)
    except Exception as err:
        # almost always a scikit-learn version mismatch
        st.error(
            f"Couldn't load the model: {err}\n\nInstall the scikit-learn version "
            "it was trained with (`pip install scikit-learn==<version>`)."
        )
        return

    with st.sidebar:
        st.header("Decision settings")
        threshold = st.slider(
            "Decision threshold", 0.01, 0.99, float(cfg["threshold"]), 0.01,
            help="A transaction is flagged when its fraud probability is at "
                 "or above this value.",
        )
        st.caption(f"Tuned threshold from validation: **{cfg['threshold']}**")
        missed_fraud_cost = st.number_input("Cost of a missed fraud (EUR)", 0, 10_000, 100, 10)
        review_cost = st.number_input("Cost of one manual review (EUR)", 0, 1_000, 5, 1)
        st.divider()
        st.caption(f"Model: `{type(model[-1]).__name__}`, {len(features)} features")

    sample = load_sample()
    single, batch, about = st.tabs(["Single transaction", "Batch CSV", "About the model"])

    with single:
        single_transaction_tab(model, features, threshold, sample)
    with batch:
        batch_tab(model, features, threshold, missed_fraud_cost, review_cost, sample)
    with about:
        model_info_tab(model, features, cfg)


main()