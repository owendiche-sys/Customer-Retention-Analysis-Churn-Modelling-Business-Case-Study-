# app.py
# Streamlit Churn Dashboard (Light theme, card UI, sidebar radio navigation)
# Default data file expected in the same folder as app.py:
#   Customer_Churn_Data_Large.xlsx

from __future__ import annotations

import io
import os
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
)
from sklearn.inspection import permutation_importance


DEFAULT_DATA_FILE = "Customer_Churn_Data_Large.xlsx"


# ----------------------------
# UI helpers
# ----------------------------
def inject_css() -> None:
    st.markdown(
        """
        <style>
          /* Light-only look */
          .stApp {
            background: #fafafa;
            color: #111827;
          }
          /* Sidebar */
          section[data-testid="stSidebar"] {
            background: #ffffff;
            border-right: 1px solid rgba(15, 23, 42, 0.08);
          }

          /* Card UI */
          .card {
            background: #ffffff;
            border: 1px solid rgba(15, 23, 42, 0.10);
            border-radius: 14px;
            padding: 16px 16px;
            box-shadow: 0 1px 2px rgba(0,0,0,0.04);
          }
          .card h3, .card h4 {
            margin: 0 0 8px 0;
          }
          .muted {
            color: rgba(17, 24, 39, 0.70);
            font-size: 0.92rem;
          }
          .kpi-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 12px;
          }
          .kpi {
            background: #ffffff;
            border: 1px solid rgba(15, 23, 42, 0.10);
            border-radius: 14px;
            padding: 14px 14px;
            box-shadow: 0 1px 2px rgba(0,0,0,0.04);
          }
          .kpi .label {
            color: rgba(17, 24, 39, 0.70);
            font-size: 0.85rem;
            margin-bottom: 6px;
          }
          .kpi .value {
            font-size: 1.35rem;
            font-weight: 700;
            color: #111827;
            line-height: 1.1;
          }
          .kpi .sub {
            margin-top: 6px;
            color: rgba(17, 24, 39, 0.65);
            font-size: 0.85rem;
          }

          /* Responsive KPI grid */
          @media (max-width: 1100px) {
            .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
          }
          @media (max-width: 600px) {
            .kpi-grid { grid-template-columns: repeat(1, minmax(0, 1fr)); }
          }
        </style>
        """,
        unsafe_allow_html=True,
    )


def card(title: str, body_md: str) -> None:
    st.markdown(
        f"""
        <div class="card">
          <h3>{title}</h3>
          <div class="muted">{body_md}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def kpi_card(label: str, value: str, sub: str = "") -> str:
    sub_html = f'<div class="sub">{sub}</div>' if sub else ""
    return f"""
      <div class="kpi">
        <div class="label">{label}</div>
        <div class="value">{value}</div>
        {sub_html}
      </div>
    """


def safe_read_csv(file_bytes: bytes) -> pd.DataFrame:
    # Encoding fallbacks commonly needed in real files
    for enc in ("utf-8", "utf-8-sig", "latin1"):
        try:
            return pd.read_csv(io.BytesIO(file_bytes), encoding=enc)
        except Exception:
            continue
    # Final attempt: let pandas guess
    return pd.read_csv(io.BytesIO(file_bytes))


# ----------------------------
# Data assembly
# ----------------------------
@dataclass
class DataMeta:
    source_label: str
    rows_customers: int
    churn_rate: float


def _coerce_dates(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce")
    return df


def assemble_customer_level_from_excel(excel_obj) -> pd.DataFrame:
    """
    Builds a customer-level feature table from the provided workbook:
    - Customer_Demographics
    - Transaction_History
    - Customer_Service
    - Online_Activity
    - Churn_Status
    """
    xls = pd.ExcelFile(excel_obj)

    required_sheets = {
        "Customer_Demographics",
        "Transaction_History",
        "Customer_Service",
        "Online_Activity",
        "Churn_Status",
    }
    available = set(xls.sheet_names)
    missing_sheets = sorted(list(required_sheets - available))
    if missing_sheets:
        raise ValueError(
            "Workbook is missing required sheets: " + ", ".join(missing_sheets)
        )

    demo = pd.read_excel(xls, sheet_name="Customer_Demographics")
    txn = pd.read_excel(xls, sheet_name="Transaction_History")
    svc = pd.read_excel(xls, sheet_name="Customer_Service")
    online = pd.read_excel(xls, sheet_name="Online_Activity")
    churn = pd.read_excel(xls, sheet_name="Churn_Status")

    # Basic validation
    for name, df in {
        "Customer_Demographics": demo,
        "Transaction_History": txn,
        "Customer_Service": svc,
        "Online_Activity": online,
        "Churn_Status": churn,
    }.items():
        if "CustomerID" not in df.columns:
            raise ValueError(f"{name} sheet must contain CustomerID.")

    # Coerce dates
    txn = _coerce_dates(txn, ["TransactionDate"])
    svc = _coerce_dates(svc, ["InteractionDate"])
    online = _coerce_dates(online, ["LastLoginDate"])

    # Transaction aggregates
    txn_agg = txn.groupby("CustomerID", as_index=False).agg(
        txn_count=("TransactionID", "count"),
        total_spent=("AmountSpent", "sum"),
        avg_spent=("AmountSpent", "mean"),
        max_spent=("AmountSpent", "max"),
        unique_categories=("ProductCategory", pd.Series.nunique),
    )
    # Mode category (most frequent)
    if "ProductCategory" in txn.columns:
        cat_mode = (
            txn.groupby("CustomerID")["ProductCategory"]
            .agg(lambda s: s.dropna().mode().iloc[0] if not s.dropna().mode().empty else np.nan)
            .reset_index()
            .rename(columns={"ProductCategory": "top_product_category"})
        )
        txn_agg = txn_agg.merge(cat_mode, on="CustomerID", how="left")

    # Days since last transaction relative to dataset max date (stable, stand-alone)
    if "TransactionDate" in txn.columns:
        max_date = txn["TransactionDate"].max()
        last_txn = (
            txn.groupby("CustomerID")["TransactionDate"]
            .max()
            .reset_index()
            .rename(columns={"TransactionDate": "last_txn_date"})
        )
        last_txn["days_since_last_txn"] = (max_date - last_txn["last_txn_date"]).dt.days
        txn_agg = txn_agg.merge(last_txn[["CustomerID", "days_since_last_txn"]], on="CustomerID", how="left")

    # Service aggregates
    svc["ResolutionStatus"] = svc.get("ResolutionStatus", pd.Series(dtype="object")).astype(str)
    svc["InteractionType"] = svc.get("InteractionType", pd.Series(dtype="object")).astype(str)

    svc_agg = svc.groupby("CustomerID", as_index=False).agg(
        interaction_count=("InteractionID", "count"),
    )
    svc_agg["unresolved_count"] = (
        svc.groupby("CustomerID")["ResolutionStatus"]
        .apply(lambda s: int((s.str.lower() == "unresolved").sum()))
        .values
    )
    svc_agg["complaint_count"] = (
        svc.groupby("CustomerID")["InteractionType"]
        .apply(lambda s: int(s.str.lower().str.contains("complaint", na=False).sum()))
        .values
    )

    # Online features
    online_agg = online.copy()
    if "LoginFrequency" in online_agg.columns:
        online_agg["LoginFrequency"] = pd.to_numeric(online_agg["LoginFrequency"], errors="coerce")
    # Days since last login relative to dataset max login date
    if "LastLoginDate" in online_agg.columns:
        max_login = online_agg["LastLoginDate"].max()
        online_agg["days_since_last_login"] = (max_login - online_agg["LastLoginDate"]).dt.days

    online_keep = ["CustomerID"]
    for c in ["LoginFrequency", "ServiceUsage", "days_since_last_login"]:
        if c in online_agg.columns:
            online_keep.append(c)
    online_agg = online_agg[online_keep]

    # Target
    churn = churn.copy()
    if "ChurnStatus" not in churn.columns:
        # Attempt to auto-detect
        candidate = [c for c in churn.columns if "churn" in c.lower()]
        if not candidate:
            raise ValueError("Churn_Status sheet must contain a ChurnStatus column.")
        churn = churn.rename(columns={candidate[0]: "ChurnStatus"})

    churn["ChurnStatus"] = pd.to_numeric(churn["ChurnStatus"], errors="coerce")
    churn["ChurnStatus"] = churn["ChurnStatus"].fillna(0).astype(int)

    # Merge all
    df = demo.merge(online_agg, on="CustomerID", how="left")
    df = df.merge(txn_agg, on="CustomerID", how="left")
    df = df.merge(svc_agg, on="CustomerID", how="left")
    df = df.merge(churn[["CustomerID", "ChurnStatus"]], on="CustomerID", how="inner")

    # Safe numeric conversions
    for c in ["Age", "total_spent", "avg_spent", "max_spent", "txn_count", "unique_categories",
              "interaction_count", "unresolved_count", "complaint_count", "days_since_last_txn",
              "days_since_last_login", "LoginFrequency"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    return df


@st.cache_data(show_spinner=False)
def load_dataset(use_uploaded_file: bool, uploaded_file) -> Tuple[pd.DataFrame, DataMeta]:
    if use_uploaded_file and uploaded_file is not None:
        name = uploaded_file.name
        data = uploaded_file.read()
        ext = os.path.splitext(name)[1].lower()

        if ext in [".xlsx", ".xls"]:
            df = assemble_customer_level_from_excel(io.BytesIO(data))
        elif ext == ".csv":
            df = safe_read_csv(data)
        else:
            raise ValueError("Unsupported file type. Please upload a CSV or Excel workbook.")

        churn_col = _detect_target(df)
        churn_rate = float(df[churn_col].mean()) if churn_col in df.columns else float("nan")
        return df, DataMeta(source_label=f"Uploaded file: {name}", rows_customers=len(df), churn_rate=churn_rate)

    # Default: load from disk next to app.py
    if os.path.exists(DEFAULT_DATA_FILE):
        df = assemble_customer_level_from_excel(DEFAULT_DATA_FILE)
        churn_col = _detect_target(df)
        churn_rate = float(df[churn_col].mean()) if churn_col in df.columns else float("nan")
        return df, DataMeta(source_label=f"Default file: {DEFAULT_DATA_FILE}", rows_customers=len(df), churn_rate=churn_rate)

    # Fallback: try common names
    for candidate in ["data.csv", "data.xlsx", "dataset.csv", "dataset.xlsx"]:
        if os.path.exists(candidate):
            if candidate.lower().endswith(".csv"):
                with open(candidate, "rb") as f:
                    df = safe_read_csv(f.read())
            else:
                df = assemble_customer_level_from_excel(candidate)
            churn_col = _detect_target(df)
            churn_rate = float(df[churn_col].mean()) if churn_col in df.columns else float("nan")
            return df, DataMeta(source_label=f"Fallback file: {candidate}", rows_customers=len(df), churn_rate=churn_rate)

    raise FileNotFoundError(
        f"Could not find {DEFAULT_DATA_FILE} (or a fallback) next to app.py. "
        "Place the file in the same folder as app.py, or use the upload option in the sidebar."
    )


def _detect_target(df: pd.DataFrame) -> str:
    # Prefer exact known name
    if "ChurnStatus" in df.columns:
        return "ChurnStatus"
    # Otherwise, heuristic
    candidates = [c for c in df.columns if "churn" in c.lower()]
    if candidates:
        return candidates[0]
    raise ValueError("Could not detect a churn target column (expected something like ChurnStatus).")


def split_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, str]:
    target = _detect_target(df)
    y = df[target].astype(int)
    X = df.drop(columns=[target])
    return X, y, target


# ----------------------------
# Modeling
# ----------------------------
@st.cache_resource(show_spinner=False)
def train_model(df: pd.DataFrame):
    X, y, _ = split_features_target(df)

    # Drop obvious IDs if present
    X = X.copy()
    for id_col in ["CustomerID", "TransactionID", "InteractionID"]:
        if id_col in X.columns:
            X = X.drop(columns=[id_col])

    # Identify column types
    cat_cols = [c for c in X.columns if X[c].dtype == "object" or str(X[c].dtype).startswith("category")]
    num_cols = [c for c in X.columns if c not in cat_cols]

    # Preprocess
    numeric_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
    ])
    categorical_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    pre = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, num_cols),
            ("cat", categorical_pipe, cat_cols),
        ],
        remainder="drop",
    )

    clf = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        n_jobs=None,
    )

    pipe = Pipeline(steps=[("pre", pre), ("clf", clf)])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    pipe.fit(X_train, y_train)

    proba = pipe.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, proba)

    return {
        "pipeline": pipe,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "proba_test": proba,
        "auc": auc,
    }


def metrics_at_threshold(y_true: np.ndarray, proba: np.ndarray, thr: float) -> dict:
    pred = (proba >= thr).astype(int)
    return {
        "threshold": thr,
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, pred),
    }


# ----------------------------
# Pages
# ----------------------------
def page_summary(df: pd.DataFrame, meta: DataMeta) -> None:
    st.title("Customer Churn Dashboard")
    st.caption(meta.source_label)

    _, y, _ = split_features_target(df)
    churn_rate = float(y.mean())
    customers = len(df)

    # KPI cards (ONLY on summary page)
    total_spent = float(df["total_spent"].fillna(0).sum()) if "total_spent" in df.columns else float("nan")
    avg_login = float(df["LoginFrequency"].mean()) if "LoginFrequency" in df.columns else float("nan")
    unresolved = int(df["unresolved_count"].fillna(0).sum()) if "unresolved_count" in df.columns else 0

    kpis_html = f"""
    <div class="kpi-grid">
      {kpi_card("Customers", f"{customers:,}", "Customer-level records")}
      {kpi_card("Churn rate", f"{churn_rate:.1%}", "Share of customers who churned")}
      {kpi_card("Total spend", f"{total_spent:,.0f}" if np.isfinite(total_spent) else "Not available", "Aggregate transaction spend")}
      {kpi_card("Unresolved cases", f"{unresolved:,}", "Total unresolved service interactions")}
    </div>
    """
    st.markdown(kpis_html, unsafe_allow_html=True)

    st.write("")

    c1, c2 = st.columns([1.2, 1.0], gap="large")

    with c1:
        card(
            "Dataset overview",
            f"""
            • Customer-level rows: {len(df):,}<br>
            • Columns: {df.shape[1]:,}<br>
            • Missing values: {int(df.isna().sum().sum()):,}<br>
            • Target: ChurnStatus (0 = active, 1 = churned)
            """.strip(),
        )

    with c2:
        # Churn by a key segment if available
        seg_col = None
        for candidate in ["IncomeLevel", "ServiceUsage", "MaritalStatus", "Gender"]:
            if candidate in df.columns:
                seg_col = candidate
                break

        if seg_col:
            seg = (
                df.groupby(seg_col)["ChurnStatus"]
                .mean()
                .sort_values(ascending=False)
                .reset_index()
                .rename(columns={"ChurnStatus": "Churn rate"})
            )
            st.markdown('<div class="card"><h3>Churn rate by segment</h3>', unsafe_allow_html=True)
            st.dataframe(seg, use_container_width=True, hide_index=True)
            st.markdown("</div>", unsafe_allow_html=True)
        else:
            card("Churn rate by segment", "No segment columns were found for a grouped churn view.")

    st.write("")
    st.markdown('<div class="card"><h3>Quick distributions</h3>', unsafe_allow_html=True)
    q1, q2, q3 = st.columns(3, gap="medium")

    with q1:
        if "Age" in df.columns:
            st.subheader("Age")
            st.bar_chart(df["Age"].dropna().astype(float).clip(0, 120).value_counts().sort_index())
        else:
            st.write("Age column not available.")

    with q2:
        if "total_spent" in df.columns:
            st.subheader("Total spend")
            st.bar_chart(df["total_spent"].fillna(0).clip(lower=0).round().value_counts().head(25))
        else:
            st.write("Total spend column not available.")

    with q3:
        if "LoginFrequency" in df.columns:
            st.subheader("Login frequency")
            st.bar_chart(df["LoginFrequency"].dropna().round().value_counts().sort_index())
        else:
            st.write("LoginFrequency column not available.")

    st.markdown("</div>", unsafe_allow_html=True)


def page_exploration(df: pd.DataFrame) -> None:
    st.title("Exploration")
    st.caption("Filter the customer base and inspect churn patterns across segments.")

    filters = st.container()
    with filters:
        st.markdown('<div class="card"><h3>Filters</h3>', unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns(4, gap="medium")

        def multiselect_or_all(col: str, container):
            if col in df.columns:
                options = sorted([x for x in df[col].dropna().unique().tolist()])
                return container.multiselect(col, options, default=options)
            return None

        gender_sel = multiselect_or_all("Gender", c1)
        income_sel = multiselect_or_all("IncomeLevel", c2)
        marital_sel = multiselect_or_all("MaritalStatus", c3)
        usage_sel = multiselect_or_all("ServiceUsage", c4)
        st.markdown("</div>", unsafe_allow_html=True)

    dff = df.copy()
    if gender_sel is not None:
        dff = dff[dff["Gender"].isin(gender_sel)]
    if income_sel is not None:
        dff = dff[dff["IncomeLevel"].isin(income_sel)]
    if marital_sel is not None:
        dff = dff[dff["MaritalStatus"].isin(marital_sel)]
    if usage_sel is not None:
        dff = dff[dff["ServiceUsage"].isin(usage_sel)]

    if len(dff) == 0:
        st.warning("No rows match the current filters.")
        return

    churn_rate = float(dff["ChurnStatus"].mean())

    st.markdown('<div class="card"><h3>Filtered summary</h3>', unsafe_allow_html=True)
    st.write(f"Rows: {len(dff):,}")
    st.write(f"Churn rate: {churn_rate:.1%}")
    st.markdown("</div>", unsafe_allow_html=True)

    st.write("")
    st.markdown('<div class="card"><h3>Segment churn</h3>', unsafe_allow_html=True)
    seg_col = st.selectbox(
        "Group by",
        [c for c in ["IncomeLevel", "ServiceUsage", "MaritalStatus", "Gender", "top_product_category"] if c in dff.columns],
        index=0 if any(c in dff.columns for c in ["IncomeLevel", "ServiceUsage", "MaritalStatus", "Gender", "top_product_category"]) else None,
    )
    if seg_col:
        seg = (
            dff.groupby(seg_col)["ChurnStatus"]
            .mean()
            .sort_values(ascending=False)
            .reset_index()
            .rename(columns={"ChurnStatus": "Churn rate"})
        )
        st.dataframe(seg, use_container_width=True, hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)

    st.write("")
    st.markdown('<div class="card"><h3>Key numeric relationships</h3>', unsafe_allow_html=True)
    num_candidates = [c for c in ["Age", "total_spent", "txn_count", "unresolved_count", "complaint_count", "LoginFrequency"] if c in dff.columns]
    if len(num_candidates) >= 1:
        xcol = st.selectbox("Numeric variable", num_candidates, index=0)
        if xcol:
            tmp = dff[[xcol, "ChurnStatus"]].copy()
            tmp[xcol] = pd.to_numeric(tmp[xcol], errors="coerce")
            tmp = tmp.dropna()
            if len(tmp) >= 10:
                # Bin for a stable churn-by-level view
                tmp["bin"] = pd.qcut(tmp[xcol], q=min(10, max(2, tmp[xcol].nunique() // 2)), duplicates="drop")
                by_bin = tmp.groupby("bin")["ChurnStatus"].mean().reset_index()
                by_bin["bin"] = by_bin["bin"].astype(str)
                st.dataframe(by_bin.rename(columns={"ChurnStatus": "Churn rate"}), use_container_width=True, hide_index=True)
            else:
                st.write("Not enough valid values after cleaning to show this relationship.")
    else:
        st.write("No supported numeric fields were found for relationship exploration.")
    st.markdown("</div>", unsafe_allow_html=True)

    st.write("")
    st.markdown('<div class="card"><h3>Preview</h3>', unsafe_allow_html=True)
    st.dataframe(dff.head(30), use_container_width=True, hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)


def page_model(df: pd.DataFrame) -> None:
    st.title("Model")
    st.caption("Train a churn prediction model and review performance with adjustable decision thresholds.")

    model_artifacts = train_model(df)
    pipe = model_artifacts["pipeline"]
    X_test = model_artifacts["X_test"]
    y_test = model_artifacts["y_test"].to_numpy()
    proba = model_artifacts["proba_test"]

    st.markdown('<div class="card"><h3>Performance summary</h3>', unsafe_allow_html=True)
    st.write(f"ROC AUC: {model_artifacts['auc']:.3f}")
    st.write("Use the threshold control below to see how accuracy, precision, and recall change.")
    st.markdown("</div>", unsafe_allow_html=True)

    st.write("")
    thr = st.slider("Decision threshold", min_value=0.05, max_value=0.95, value=0.50, step=0.01)
    m = metrics_at_threshold(y_test, proba, thr)

    # Metrics table (not KPI cards)
    metrics_df = pd.DataFrame([{
        "Threshold": m["threshold"],
        "Accuracy": m["accuracy"],
        "Precision": m["precision"],
        "Recall": m["recall"],
        "F1": m["f1"],
    }])
    st.markdown('<div class="card"><h3>Metrics at selected threshold</h3>', unsafe_allow_html=True)
    st.dataframe(metrics_df, use_container_width=True, hide_index=True)
    cm = m["confusion_matrix"]
    st.write("Confusion matrix (rows = actual, columns = predicted):")
    st.dataframe(pd.DataFrame(cm, index=["Actual 0", "Actual 1"], columns=["Pred 0", "Pred 1"]), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    # Curves
    st.write("")
    st.markdown('<div class="card"><h3>Curves</h3>', unsafe_allow_html=True)

    fpr, tpr, _ = roc_curve(y_test, proba)
    pr, rc, _ = precision_recall_curve(y_test, proba)

    import matplotlib.pyplot as plt

    fig1 = plt.figure()
    plt.plot(fpr, tpr)
    plt.plot([0, 1], [0, 1])
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title("ROC curve")
    st.pyplot(fig1, clear_figure=True)

    fig2 = plt.figure()
    plt.plot(rc, pr)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-recall curve")
    st.pyplot(fig2, clear_figure=True)

    # Threshold tradeoff chart
    thresholds = np.linspace(0.05, 0.95, 19)
    rows = []
    for t in thresholds:
        mt = metrics_at_threshold(y_test, proba, float(t))
        rows.append([t, mt["accuracy"], mt["precision"], mt["recall"], mt["f1"]])
    tdf = pd.DataFrame(rows, columns=["Threshold", "Accuracy", "Precision", "Recall", "F1"])

    fig3 = plt.figure()
    plt.plot(tdf["Threshold"], tdf["Precision"], label="Precision")
    plt.plot(tdf["Threshold"], tdf["Recall"], label="Recall")
    plt.plot(tdf["Threshold"], tdf["F1"], label="F1")
    plt.xlabel("Threshold")
    plt.ylabel("Score")
    plt.title("Threshold tradeoffs")
    plt.legend()
    st.pyplot(fig3, clear_figure=True)

    st.markdown("</div>", unsafe_allow_html=True)

    # Predictions preview
    st.write("")
    st.markdown('<div class="card"><h3>Prediction preview</h3>', unsafe_allow_html=True)
    pred = (proba >= thr).astype(int)
    out = X_test.copy()
    out["predicted_probability"] = proba
    out["predicted_churn"] = pred
    out["actual_churn"] = y_test
    st.dataframe(out.head(30), use_container_width=True, hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)


def page_insights(df: pd.DataFrame) -> None:
    st.title("Insights")
    st.caption("Key findings based on observed data patterns and model behavior.")

    # Train once for model-driven insights
    model_artifacts = train_model(df)
    pipe = model_artifacts["pipeline"]
    X_test = model_artifacts["X_test"]
    y_test = model_artifacts["y_test"].to_numpy()
    proba = model_artifacts["proba_test"]

    # 1) Data-driven insights
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.header("1. Data-driven insights")

    churn_rate = float(df["ChurnStatus"].mean())
    st.write(f"Overall churn rate is {churn_rate:.1%} across {len(df):,} customers.")

    # Segment insights
    segs = [c for c in ["IncomeLevel", "ServiceUsage", "MaritalStatus", "Gender"] if c in df.columns]
    if segs:
        seg_col = segs[0]
        seg_view = (
            df.groupby(seg_col)["ChurnStatus"]
            .mean()
            .sort_values(ascending=False)
            .reset_index()
            .rename(columns={"ChurnStatus": "Churn rate"})
        )
        top_seg = seg_view.iloc[0]
        bot_seg = seg_view.iloc[-1]
        st.write(
            f"Churn varies by {seg_col}. The highest-churn segment is '{top_seg[seg_col]}' at {float(top_seg['Churn rate']):.1%}, "
            f"while the lowest-churn segment is '{bot_seg[seg_col]}' at {float(bot_seg['Churn rate']):.1%}."
        )
        st.dataframe(seg_view, use_container_width=True, hide_index=True)

    # Numeric patterns
    numeric_cols = [c for c in ["Age", "total_spent", "txn_count", "unresolved_count", "complaint_count", "LoginFrequency"] if c in df.columns]
    if numeric_cols:
        corr_rows = []
        for c in numeric_cols:
            x = pd.to_numeric(df[c], errors="coerce")
            if x.notna().sum() > 10:
                corr = np.corrcoef(x.fillna(x.median()), df["ChurnStatus"])[0, 1]
                corr_rows.append((c, float(corr)))
        if corr_rows:
            corr_df = pd.DataFrame(corr_rows, columns=["Variable", "Correlation with churn"]).sort_values(
                "Correlation with churn", ascending=False
            )
            st.write("Correlation snapshot (directional, not causal):")
            st.dataframe(corr_df, use_container_width=True, hide_index=True)

    # Simple descriptive stats
    st.write("Descriptive statistics for numeric features:")
    if numeric_cols:
        desc = df[numeric_cols].describe().T.reset_index().rename(columns={"index": "Feature"})
        st.dataframe(desc, use_container_width=True, hide_index=True)
    else:
        st.write("No supported numeric columns were found for descriptive statistics.")

    st.markdown("</div>", unsafe_allow_html=True)

    st.write("")

    # 2) Model-driven insights
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.header("2. Model-driven insights")

    st.write(f"The model achieves ROC AUC of {model_artifacts['auc']:.3f} on the test split.")

    # Permutation importance on raw columns (pipeline handles preprocessing)
    st.subheader("Feature importance")
    try:
        # Limit runtime by using a sample if needed
        X_imp = X_test.copy()
        y_imp = y_test.copy()
        if len(X_imp) > 600:
            X_imp = X_imp.sample(600, random_state=42)
            y_imp = y_imp[: len(X_imp)]

        perm = permutation_importance(
            pipe,
            X_imp,
            y_imp,
            n_repeats=5,
            random_state=42,
            scoring="roc_auc",
        )
        imp_df = pd.DataFrame({
            "Feature": X_imp.columns,
            "Importance (AUC decrease)": perm.importances_mean,
        }).sort_values("Importance (AUC decrease)", ascending=False)

        st.dataframe(imp_df.head(15), use_container_width=True, hide_index=True)
        top = imp_df.iloc[0]
        st.write(
            f"The most influential feature by permutation importance is '{top['Feature']}', "
            f"with an average AUC decrease of {float(top['Importance (AUC decrease)']):.4f} when shuffled."
        )
    except Exception as e:
        st.write("Feature importance could not be computed for this dataset configuration.")
        st.write(f"Details: {e}")

    # Probability bands
    st.subheader("Probability bands")
    bands = pd.cut(proba, bins=[0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0], include_lowest=True)
    band_df = pd.DataFrame({"band": bands.astype(str), "actual": y_test})
    band_view = band_df.groupby("band")["actual"].agg(["count", "mean"]).reset_index()
    band_view = band_view.rename(columns={"count": "Customers", "mean": "Observed churn rate"})
    st.dataframe(band_view, use_container_width=True, hide_index=True)

    # Threshold tradeoffs (explicit)
    st.subheader("Threshold tradeoffs")
    thr = st.slider("Operational threshold", min_value=0.05, max_value=0.95, value=0.50, step=0.01, key="ins_thr")
    mt = metrics_at_threshold(y_test, proba, thr)
    trade = pd.DataFrame([{
        "Threshold": thr,
        "Accuracy": mt["accuracy"],
        "Precision": mt["precision"],
        "Recall": mt["recall"],
        "F1": mt["f1"],
    }])
    st.dataframe(trade, use_container_width=True, hide_index=True)

    cm = mt["confusion_matrix"]
    st.write("Confusion matrix (rows = actual, columns = predicted):")
    st.dataframe(pd.DataFrame(cm, index=["Actual 0", "Actual 1"], columns=["Pred 0", "Pred 1"]), use_container_width=True)

    st.write(
        "Higher thresholds typically increase precision but reduce recall. "
        "Choose a threshold based on the relative cost of false positives versus false negatives."
    )

    st.markdown("</div>", unsafe_allow_html=True)


def page_data(df: pd.DataFrame) -> None:
    st.title("Data")
    st.caption("Inspect the customer-level modeling table used by this dashboard.")

    st.markdown('<div class="card"><h3>Column health</h3>', unsafe_allow_html=True)
    missing = df.isna().mean().sort_values(ascending=False).reset_index()
    missing.columns = ["Column", "Missing share"]
    st.dataframe(missing, use_container_width=True, hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)

    st.write("")
    st.markdown('<div class="card"><h3>Preview</h3>', unsafe_allow_html=True)
    st.dataframe(df.head(200), use_container_width=True, hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)


# ----------------------------
# App
# ----------------------------
def main() -> None:
    st.set_page_config(
        page_title="Customer Churn Dashboard",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_css()

    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Go to",
        ["Summary", "Exploration", "Model", "Insights", "Data"],
        index=0,
    )

    st.sidebar.write("")
    st.sidebar.subheader("Data loading")

    use_upload = st.sidebar.toggle("Use uploaded file instead of default", value=False)
    uploaded = st.sidebar.file_uploader(
        "Upload a dataset file",
        type=["csv", "xlsx", "xls"],
        help="Supported formats: CSV or Excel. If you upload the provided workbook, the app will assemble customer-level features automatically.",
    )

    try:
        df, meta = load_dataset(use_upload, uploaded)
    except Exception as e:
        st.error("Data could not be loaded.")
        st.write(str(e))
        return

    # Ensure target exists and is clean
    target = _detect_target(df)
    df[target] = pd.to_numeric(df[target], errors="coerce").fillna(0).astype(int)

    # Basic guardrails: enforce customer-level expectation
    if df[target].nunique() > 2:
        st.warning("Target column has more than two unique values. This app expects a binary churn label.")

    # Route
    if page == "Summary":
        page_summary(df, meta)
    elif page == "Exploration":
        page_exploration(df)
    elif page == "Model":
        page_model(df)
    elif page == "Insights":
        page_insights(df)
    elif page == "Data":
        page_data(df)


if __name__ == "__main__":
    main()
