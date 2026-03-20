
from __future__ import annotations

import io
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


DEFAULT_DATA_FILE = "Customer_Churn_Data_Large.xlsx"
ALT_FILES = ["data.csv", "data.xlsx", "dataset.csv", "dataset.xlsx"]


# ----------------------------
# Styling
# ----------------------------
def inject_css() -> None:
    st.markdown(
        """
        <style>
          .stApp {
            background: #f7f8fa;
            color: #0f172a;
          }
          section[data-testid="stSidebar"] {
            background: #ffffff;
            border-right: 1px solid rgba(15, 23, 42, 0.08);
          }
          .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
            max-width: 1400px;
          }
          .hero {
            background: linear-gradient(180deg, #ffffff 0%, #fbfcff 100%);
            border: 1px solid rgba(15, 23, 42, 0.08);
            border-radius: 22px;
            padding: 24px 24px 20px 24px;
            box-shadow: 0 10px 30px rgba(15, 23, 42, 0.05);
            margin-bottom: 14px;
          }
          .eyebrow {
            color: #64748b;
            font-size: 0.82rem;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            font-weight: 700;
            margin-bottom: 6px;
          }
          .hero h1 {
            margin: 0;
            font-size: 2rem;
            line-height: 1.15;
            color: #0f172a;
          }
          .hero p {
            margin: 10px 0 0 0;
            color: #475569;
            font-size: 1rem;
            line-height: 1.6;
            max-width: 1000px;
          }
          .section-title {
            margin-top: 0.35rem;
            margin-bottom: 0.9rem;
            font-size: 1.25rem;
            color: #0f172a;
            font-weight: 700;
          }
          .panel {
            background: #ffffff;
            border: 1px solid rgba(15, 23, 42, 0.08);
            border-radius: 18px;
            padding: 18px;
            box-shadow: 0 8px 24px rgba(15, 23, 42, 0.04);
          }
          .panel-title {
            margin: 0 0 0.55rem 0;
            color: #0f172a;
            font-size: 1.02rem;
            font-weight: 700;
          }
          .muted {
            color: #64748b;
            font-size: 0.93rem;
            line-height: 1.6;
          }
          .metric-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 12px;
            margin: 12px 0 18px 0;
          }
          .metric-card {
            background: #ffffff;
            border: 1px solid rgba(15, 23, 42, 0.08);
            border-radius: 18px;
            padding: 16px;
            box-shadow: 0 8px 24px rgba(15, 23, 42, 0.04);
          }
          .metric-label {
            color: #64748b;
            font-size: 0.82rem;
            margin-bottom: 6px;
          }
          .metric-value {
            color: #0f172a;
            font-size: 1.55rem;
            font-weight: 800;
            line-height: 1.1;
          }
          .metric-sub {
            color: #64748b;
            font-size: 0.84rem;
            margin-top: 6px;
            line-height: 1.5;
          }
          .insight-list {
            margin: 0;
            padding-left: 1.05rem;
            color: #334155;
          }
          .insight-list li {
            margin-bottom: 0.5rem;
            line-height: 1.5;
          }
          .pill {
            display: inline-block;
            padding: 6px 10px;
            border-radius: 999px;
            background: #f1f5f9;
            border: 1px solid rgba(15, 23, 42, 0.06);
            color: #334155;
            font-size: 0.8rem;
            margin-right: 8px;
            margin-bottom: 8px;
          }
          .divider {
            margin: 10px 0 14px 0;
            border-top: 1px solid rgba(15, 23, 42, 0.08);
          }
          @media (max-width: 1100px) {
            .metric-grid {
              grid-template-columns: repeat(2, minmax(0, 1fr));
            }
          }
          @media (max-width: 650px) {
            .metric-grid {
              grid-template-columns: repeat(1, minmax(0, 1fr));
            }
            .hero h1 {
              font-size: 1.55rem;
            }
          }
        </style>
        """,
        unsafe_allow_html=True,
    )


def metric_card(label: str, value: str, sub: str = "") -> str:
    sub_html = f'<div class="metric-sub">{sub}</div>' if sub else ""
    return (
        '<div class="metric-card">'
        f'<div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div>'
        f'{sub_html}'
        '</div>'
    )


def render_metric_grid(cards: List[str]) -> None:
    html = '<div class="metric-grid">' + "".join(cards) + "</div>"
    st.markdown(html, unsafe_allow_html=True)


def render_panel_title(title: str, subtitle: Optional[str] = None) -> None:
    if subtitle:
        st.markdown(
            f'<div class="panel"><div class="panel-title">{title}</div>'
            f'<div class="muted">{subtitle}</div></div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(f'<div class="panel"><div class="panel-title">{title}</div></div>', unsafe_allow_html=True)


def panel_open(title: str, subtitle: Optional[str] = None) -> None:
    if subtitle:
        st.markdown(
            f'<div class="panel"><div class="panel-title">{title}</div>'
            f'<div class="muted" style="margin-bottom:10px;">{subtitle}</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(f'<div class="panel"><div class="panel-title">{title}</div>', unsafe_allow_html=True)


def panel_close() -> None:
    st.markdown("</div>", unsafe_allow_html=True)


# ----------------------------
# Data helpers
# ----------------------------
@dataclass
class DataMeta:
    source_label: str
    rows: int
    cols: int
    target_col: str
    is_workbook: bool


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [str(c).strip() for c in out.columns]
    return out


def safe_read_csv(file_bytes: bytes) -> pd.DataFrame:
    for enc in ("utf-8", "utf-8-sig", "latin1"):
        try:
            return normalize_columns(pd.read_csv(io.BytesIO(file_bytes), encoding=enc))
        except Exception:
            continue
    return normalize_columns(pd.read_csv(io.BytesIO(file_bytes)))


def safe_read_excel(excel_obj, sheet_name=0) -> pd.DataFrame:
    return normalize_columns(pd.read_excel(excel_obj, sheet_name=sheet_name))


def _coerce_dates(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        if c in out.columns:
            out[c] = pd.to_datetime(out[c], errors="coerce")
    return out


def detect_target(df: pd.DataFrame) -> str:
    preferred = ["ChurnStatus", "Churn", "churn", "Exited", "Attrition", "target", "label"]
    for col in preferred:
        if col in df.columns:
            return col
    churn_like = [c for c in df.columns if "churn" in c.lower()]
    if churn_like:
        return churn_like[0]
    raise ValueError("Could not detect a binary churn target column.")


def coerce_binary_target(series: pd.Series) -> pd.Series:
    s = series.copy()
    if s.dtype == "object":
        s = s.astype(str).str.strip().str.lower().map(
            {"yes": 1, "no": 0, "true": 1, "false": 0, "1": 1, "0": 0}
        )
    s_num = pd.to_numeric(s, errors="coerce")
    if s_num.dropna().empty:
        raise ValueError("Target column could not be converted into a binary label.")
    uniq = sorted(pd.Series(s_num.dropna().unique()).astype(float).tolist())
    if set(uniq).issubset({0.0, 1.0}):
        return s_num.fillna(0).astype(int)
    return (s_num.fillna(0) > 0).astype(int)


def assemble_customer_level_from_workbook(excel_obj) -> pd.DataFrame:
    xls = pd.ExcelFile(excel_obj)
    sheet_names = set(xls.sheet_names)

    required = {
        "Customer_Demographics",
        "Transaction_History",
        "Customer_Service",
        "Online_Activity",
        "Churn_Status",
    }

    if not required.issubset(sheet_names):
        # Fallback to first sheet if this is a regular Excel table rather than the workbook structure
        return safe_read_excel(xls, sheet_name=0)

    demo = safe_read_excel(xls, "Customer_Demographics")
    txn = safe_read_excel(xls, "Transaction_History")
    svc = safe_read_excel(xls, "Customer_Service")
    online = safe_read_excel(xls, "Online_Activity")
    churn = safe_read_excel(xls, "Churn_Status")

    for name, frame in {
        "Customer_Demographics": demo,
        "Transaction_History": txn,
        "Customer_Service": svc,
        "Online_Activity": online,
        "Churn_Status": churn,
    }.items():
        if "CustomerID" not in frame.columns:
            raise ValueError(f"{name} must contain CustomerID.")

    txn = _coerce_dates(txn, ["TransactionDate"])
    svc = _coerce_dates(svc, ["InteractionDate"])
    online = _coerce_dates(online, ["LastLoginDate"])

    txn_agg = pd.DataFrame({"CustomerID": demo["CustomerID"].drop_duplicates()})

    if "TransactionID" in txn.columns:
        base_txn = txn.groupby("CustomerID", as_index=False).agg(txn_count=("TransactionID", "count"))
        txn_agg = txn_agg.merge(base_txn, on="CustomerID", how="left")

    if "AmountSpent" in txn.columns:
        spent = txn.groupby("CustomerID", as_index=False).agg(
            total_spent=("AmountSpent", "sum"),
            avg_spent=("AmountSpent", "mean"),
            max_spent=("AmountSpent", "max"),
            median_spent=("AmountSpent", "median"),
        )
        txn_agg = txn_agg.merge(spent, on="CustomerID", how="left")

    if "ProductCategory" in txn.columns:
        cats = txn.groupby("CustomerID", as_index=False).agg(
            unique_categories=("ProductCategory", pd.Series.nunique)
        )
        top_cat = (
            txn.groupby("CustomerID")["ProductCategory"]
            .agg(lambda s: s.dropna().mode().iloc[0] if not s.dropna().mode().empty else np.nan)
            .reset_index()
            .rename(columns={"ProductCategory": "top_product_category"})
        )
        txn_agg = txn_agg.merge(cats, on="CustomerID", how="left").merge(top_cat, on="CustomerID", how="left")

    if "TransactionDate" in txn.columns and txn["TransactionDate"].notna().any():
        max_date = txn["TransactionDate"].max()
        recency = (
            txn.groupby("CustomerID", as_index=False)["TransactionDate"]
            .max()
            .rename(columns={"TransactionDate": "last_txn_date"})
        )
        recency["days_since_last_txn"] = (max_date - recency["last_txn_date"]).dt.days
        txn_agg = txn_agg.merge(recency[["CustomerID", "days_since_last_txn"]], on="CustomerID", how="left")

    svc_agg = pd.DataFrame({"CustomerID": demo["CustomerID"].drop_duplicates()})
    if "InteractionID" in svc.columns:
        svc_agg = svc_agg.merge(
            svc.groupby("CustomerID", as_index=False).agg(interaction_count=("InteractionID", "count")),
            on="CustomerID",
            how="left",
        )
    if "ResolutionStatus" in svc.columns:
        temp = svc.copy()
        temp["ResolutionStatus"] = temp["ResolutionStatus"].astype(str).str.lower()
        unresolved = (
            temp.groupby("CustomerID")["ResolutionStatus"]
            .apply(lambda s: int((s == "unresolved").sum()))
            .reset_index(name="unresolved_count")
        )
        svc_agg = svc_agg.merge(unresolved, on="CustomerID", how="left")
    if "InteractionType" in svc.columns:
        temp = svc.copy()
        temp["InteractionType"] = temp["InteractionType"].astype(str).str.lower()
        complaint = (
            temp.groupby("CustomerID")["InteractionType"]
            .apply(lambda s: int(s.str.contains("complaint", na=False).sum()))
            .reset_index(name="complaint_count")
        )
        svc_agg = svc_agg.merge(complaint, on="CustomerID", how="left")
    if "InteractionDate" in svc.columns and svc["InteractionDate"].notna().any():
        max_interaction = svc["InteractionDate"].max()
        recent = (
            svc.groupby("CustomerID", as_index=False)["InteractionDate"]
            .max()
            .rename(columns={"InteractionDate": "last_interaction_date"})
        )
        recent["days_since_last_service_contact"] = (max_interaction - recent["last_interaction_date"]).dt.days
        svc_agg = svc_agg.merge(
            recent[["CustomerID", "days_since_last_service_contact"]],
            on="CustomerID",
            how="left",
        )

    online_agg = online.copy()
    keep = ["CustomerID"]
    for c in ["LoginFrequency", "ServiceUsage"]:
        if c in online_agg.columns:
            keep.append(c)
    if "LastLoginDate" in online_agg.columns and online_agg["LastLoginDate"].notna().any():
        max_login = online_agg["LastLoginDate"].max()
        online_agg["days_since_last_login"] = (max_login - online_agg["LastLoginDate"]).dt.days
        keep.append("days_since_last_login")
    online_agg = online_agg[sorted(set(keep), key=keep.index)].drop_duplicates("CustomerID")

    churn_target = detect_target(churn)
    churn = churn.rename(columns={churn_target: "ChurnStatus"})
    churn["ChurnStatus"] = coerce_binary_target(churn["ChurnStatus"])

    df = demo.merge(online_agg, on="CustomerID", how="left")
    df = df.merge(txn_agg, on="CustomerID", how="left")
    df = df.merge(svc_agg, on="CustomerID", how="left")
    df = df.merge(churn[["CustomerID", "ChurnStatus"]], on="CustomerID", how="inner")

    numeric_candidates = [
        "Age",
        "LoginFrequency",
        "txn_count",
        "total_spent",
        "avg_spent",
        "max_spent",
        "median_spent",
        "unique_categories",
        "days_since_last_txn",
        "interaction_count",
        "unresolved_count",
        "complaint_count",
        "days_since_last_service_contact",
        "days_since_last_login",
    ]
    for col in numeric_candidates:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return normalize_columns(df)


@st.cache_data(show_spinner=False)
def load_dataset(use_uploaded: bool, uploaded_file) -> Tuple[pd.DataFrame, DataMeta]:
    if use_uploaded and uploaded_file is not None:
        name = uploaded_file.name
        data = uploaded_file.read()
        ext = os.path.splitext(name)[1].lower()
        if ext in [".xlsx", ".xls"]:
            df = assemble_customer_level_from_workbook(io.BytesIO(data))
            is_workbook = True
        elif ext == ".csv":
            df = safe_read_csv(data)
            is_workbook = False
        else:
            raise ValueError("Unsupported file type. Please upload a CSV or Excel workbook.")
        target = detect_target(df)
        df[target] = coerce_binary_target(df[target])
        return df, DataMeta(
            source_label=f"Uploaded file: {name}",
            rows=int(df.shape[0]),
            cols=int(df.shape[1]),
            target_col=target,
            is_workbook=is_workbook,
        )

    if os.path.exists(DEFAULT_DATA_FILE):
        df = assemble_customer_level_from_workbook(DEFAULT_DATA_FILE)
        target = detect_target(df)
        df[target] = coerce_binary_target(df[target])
        return df, DataMeta(
            source_label=f"Default file: {DEFAULT_DATA_FILE}",
            rows=int(df.shape[0]),
            cols=int(df.shape[1]),
            target_col=target,
            is_workbook=True,
        )

    for candidate in ALT_FILES:
        if os.path.exists(candidate):
            if candidate.lower().endswith(".csv"):
                with open(candidate, "rb") as f:
                    df = safe_read_csv(f.read())
                is_workbook = False
            else:
                df = assemble_customer_level_from_workbook(candidate)
                is_workbook = True
            target = detect_target(df)
            df[target] = coerce_binary_target(df[target])
            return df, DataMeta(
                source_label=f"Fallback file: {candidate}",
                rows=int(df.shape[0]),
                cols=int(df.shape[1]),
                target_col=target,
                is_workbook=is_workbook,
            )

    raise FileNotFoundError(
        f"Could not find {DEFAULT_DATA_FILE} next to app.py. "
        "Place the file in the same folder as app.py, or upload a CSV or Excel file from the sidebar."
    )


def clean_model_frame(df: pd.DataFrame, target_col: str) -> Tuple[pd.DataFrame, pd.Series]:
    y = coerce_binary_target(df[target_col])
    X = df.drop(columns=[target_col]).copy()

    id_like = [
        c
        for c in X.columns
        if c.lower() in {"customerid", "id", "userid"} or c.lower().endswith("id")
    ]
    if id_like:
        X = X.drop(columns=id_like)

    constant_cols = [c for c in X.columns if X[c].nunique(dropna=False) <= 1]
    if constant_cols:
        X = X.drop(columns=constant_cols)

    return X, y


# ----------------------------
# Modeling
# ----------------------------
def build_preprocessor(X: pd.DataFrame) -> Tuple[ColumnTransformer, List[str], List[str]]:
    cat_cols = [
        c for c in X.columns if X[c].dtype == "object" or str(X[c].dtype).startswith("category")
    ]
    num_cols = [c for c in X.columns if c not in cat_cols]

    numeric_pipe = Pipeline([("imputer", SimpleImputer(strategy="median"))])
    categorical_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    pre = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, num_cols),
            ("cat", categorical_pipe, cat_cols),
        ],
        remainder="drop",
    )
    return pre, num_cols, cat_cols


@st.cache_resource(show_spinner=False)
def train_model_suite(df: pd.DataFrame, target_col: str, test_size: float, seed: int) -> Dict:
    X, y = clean_model_frame(df, target_col)
    stratify = y if y.nunique() == 2 else None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=float(test_size),
        random_state=int(seed),
        stratify=stratify,
    )

    pre, num_cols, cat_cols = build_preprocessor(X_train)

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=3000,
            class_weight="balanced",
            random_state=int(seed),
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=400,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=int(seed),
            n_jobs=-1,
        ),
    }

    results = {}
    for name, clf in models.items():
        pipe = Pipeline([("pre", pre), ("clf", clf)])
        pipe.fit(X_train, y_train)
        proba = pipe.predict_proba(X_test)[:, 1]
        results[name] = {
            "pipeline": pipe,
            "proba": proba,
            "auc": float(roc_auc_score(y_test, proba)) if y_test.nunique() == 2 else float("nan"),
        }

    champion_name = sorted(
        results.keys(),
        key=lambda m: (np.nan_to_num(results[m]["auc"], nan=-1), m == "Random Forest"),
        reverse=True,
    )[0]

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "results": results,
        "champion_name": champion_name,
        "champion": results[champion_name]["pipeline"],
        "champion_proba": results[champion_name]["proba"],
        "num_cols": num_cols,
        "cat_cols": cat_cols,
    }


def metrics_at_threshold(y_true: np.ndarray, proba: np.ndarray, thr: float) -> Dict:
    pred = (proba >= thr).astype(int)
    return {
        "threshold": float(thr),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, pred),
        "pred": pred,
    }


def probability_band(prob: float) -> str:
    if prob < 0.10:
        return "Very low"
    if prob < 0.25:
        return "Low"
    if prob < 0.50:
        return "Moderate"
    if prob < 0.75:
        return "Elevated"
    if prob < 0.90:
        return "High"
    return "Critical"


def probability_band_table(proba: np.ndarray, y_true: np.ndarray) -> pd.DataFrame:
    bins = [0, 0.10, 0.25, 0.50, 0.75, 0.90, 1.00]
    labels = ["0-10%", "10-25%", "25-50%", "50-75%", "75-90%", "90-100%"]
    bands = pd.cut(proba, bins=bins, labels=labels, include_lowest=True)
    out = pd.DataFrame({"Band": bands.astype(str), "actual": y_true})
    out = (
        out.groupby("Band", observed=False)
        .agg(Customers=("actual", "count"), **{"Observed churn rate": ("actual", "mean")})
        .reset_index()
    )
    return out


def threshold_table(y_true: np.ndarray, proba: np.ndarray) -> pd.DataFrame:
    rows = []
    for thr in np.arange(0.10, 0.91, 0.05):
        m = metrics_at_threshold(y_true, proba, float(thr))
        rows.append(
            {
                "Threshold": round(float(thr), 2),
                "Accuracy": m["accuracy"],
                "Precision": m["precision"],
                "Recall": m["recall"],
                "F1": m["f1"],
            }
        )
    return pd.DataFrame(rows)


def optimal_f1_threshold(y_true: np.ndarray, proba: np.ndarray) -> float:
    table = threshold_table(y_true, proba)
    best = table.sort_values(["F1", "Recall", "Precision"], ascending=False).iloc[0]
    return float(best["Threshold"])


def segment_rate_table(df: pd.DataFrame, target_col: str, col: str, top_n: int = 12) -> pd.DataFrame:
    temp = df[[col, target_col]].copy().dropna()
    temp[target_col] = coerce_binary_target(temp[target_col])
    view = (
        temp.groupby(col)[target_col]
        .agg(["mean", "count"])
        .reset_index()
        .rename(columns={"mean": "Churn rate", "count": "Customers", col: "Segment"})
        .sort_values(["Churn rate", "Customers"], ascending=[False, False])
    )
    return view.head(top_n)


def choose_best_segment_column(df: pd.DataFrame, target_col: str) -> Optional[str]:
    candidates = [
        c for c in df.columns
        if c != target_col and (df[c].dtype == "object" or str(df[c].dtype).startswith("category"))
    ]
    ranked = []
    for col in candidates:
        temp = df[[col, target_col]].dropna()
        if temp.empty or temp[col].nunique() < 2:
            continue
        rates = temp.groupby(col)[target_col].mean()
        spread = float(rates.max() - rates.min())
        ranked.append((col, spread, int(temp[col].nunique())))
    if not ranked:
        return None
    ranked.sort(key=lambda x: (x[1], x[2]), reverse=True)
    return ranked[0][0]


def numeric_binned_view(df: pd.DataFrame, target_col: str, col: str, q: int = 5) -> Optional[pd.DataFrame]:
    temp = df[[col, target_col]].copy()
    temp[col] = pd.to_numeric(temp[col], errors="coerce")
    temp[target_col] = coerce_binary_target(temp[target_col])
    temp = temp.dropna()
    if len(temp) < 20 or temp[col].nunique() < 4:
        return None
    temp["Bin"] = pd.qcut(temp[col], q=min(q, temp[col].nunique()), duplicates="drop")
    out = (
        temp.groupby("Bin", observed=False)[target_col]
        .agg(["mean", "count"])
        .reset_index()
        .rename(columns={"mean": "Churn rate", "count": "Customers"})
    )
    out["Bin"] = out["Bin"].astype(str)
    return out


def best_numeric_story(df: pd.DataFrame, target_col: str) -> Optional[Tuple[str, pd.DataFrame, float]]:
    candidates = []
    for col in df.columns:
        if col == target_col:
            continue
        x = pd.to_numeric(df[col], errors="coerce")
        if x.notna().mean() < 0.6:
            continue
        temp = pd.DataFrame({col: x, target_col: coerce_binary_target(df[target_col])}).dropna()
        if len(temp) < 20 or temp[col].nunique() < 4:
            continue
        corr = np.corrcoef(temp[col], temp[target_col])[0, 1]
        if np.isfinite(corr):
            candidates.append((col, abs(float(corr)), float(corr)))
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[1], reverse=True)
    col, _, corr = candidates[0]
    view = numeric_binned_view(df, target_col, col)
    return col, view, corr


def compare_group_rates(
    df: pd.DataFrame,
    target_col: str,
    feature_col: str,
    positive_condition
) -> Optional[Tuple[float, float, int, int]]:
    temp = df[[feature_col, target_col]].copy()
    temp[feature_col] = pd.to_numeric(temp[feature_col], errors="coerce")
    temp[target_col] = coerce_binary_target(temp[target_col])
    temp = temp.dropna()
    if temp.empty:
        return None
    pos = temp[positive_condition(temp[feature_col])]
    neg = temp[~positive_condition(temp[feature_col])]
    if len(pos) < 10 or len(neg) < 10:
        return None
    return float(pos[target_col].mean()), float(neg[target_col].mean()), int(len(pos)), int(len(neg))


def compute_data_story(df: pd.DataFrame, target_col: str) -> Dict:
    target = coerce_binary_target(df[target_col])
    overall = float(target.mean())
    story = {"overall_rate": overall}

    seg_col = choose_best_segment_column(df, target_col)
    if seg_col:
        seg_table = segment_rate_table(df, target_col, seg_col, top_n=12)
        if not seg_table.empty:
            story["segment_col"] = seg_col
            story["segment_table"] = seg_table
            story["highest_segment"] = seg_table.iloc[0].to_dict()
            story["lowest_segment"] = seg_table.sort_values("Churn rate", ascending=True).iloc[0].to_dict()

    numeric_story = best_numeric_story(df, target_col)
    if numeric_story:
        story["numeric_feature"] = numeric_story[0]
        story["numeric_view"] = numeric_story[1]
        story["numeric_corr"] = numeric_story[2]

    for feature in ["unresolved_count", "complaint_count", "days_since_last_login", "days_since_last_txn"]:
        if feature in df.columns:
            if feature in ["unresolved_count", "complaint_count"]:
                comp = compare_group_rates(df, target_col, feature, lambda s: s > 0)
            else:
                median = float(pd.to_numeric(df[feature], errors="coerce").median())
                comp = compare_group_rates(df, target_col, feature, lambda s, med=median: s >= med)
            if comp is not None:
                pos_rate, neg_rate, pos_n, neg_n = comp
                story[f"{feature}_comparison"] = {
                    "positive_rate": pos_rate,
                    "baseline_rate": neg_rate,
                    "positive_n": pos_n,
                    "baseline_n": neg_n,
                }

    return story


def plot_bar(df_plot: pd.DataFrame, x: str, y: str, title: str, color: Optional[str] = None) -> go.Figure:
    fig = px.bar(df_plot, x=x, y=y, color=color, title=title)
    fig.update_layout(
        paper_bgcolor="white",
        plot_bgcolor="white",
        title_font_size=16,
        margin=dict(l=20, r=20, t=50, b=20),
        xaxis_title=None,
        yaxis_title=None,
        legend_title_text="",
    )
    if "rate" in y.lower() or y.lower().endswith("%"):
        fig.update_yaxes(tickformat=".0%")
    return fig


def plot_roc_pr(y_true: np.ndarray, proba: np.ndarray, curve_type: str) -> go.Figure:
    if curve_type == "roc":
        fpr, tpr, _ = roc_curve(y_true, proba)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name="Model"))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Baseline"))
        fig.update_layout(
            title="ROC curve",
            xaxis_title="False positive rate",
            yaxis_title="True positive rate",
            paper_bgcolor="white",
            plot_bgcolor="white",
            margin=dict(l=20, r=20, t=50, b=20),
        )
        return fig
    precision, recall, _ = precision_recall_curve(y_true, proba)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=recall, y=precision, mode="lines", name="Model"))
    fig.update_layout(
        title="Precision-recall curve",
        xaxis_title="Recall",
        yaxis_title="Precision",
        paper_bgcolor="white",
        plot_bgcolor="white",
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return fig


def plot_confusion(cm: np.ndarray) -> go.Figure:
    text = [[str(v) for v in row] for row in cm]
    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=["Predicted active", "Predicted churn"],
            y=["Actual active", "Actual churn"],
            text=text,
            texttemplate="%{text}",
            showscale=True,
        )
    )
    fig.update_layout(
        title="Confusion matrix",
        paper_bgcolor="white",
        plot_bgcolor="white",
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return fig


def compute_permutation_importance(pipe: Pipeline, X_test: pd.DataFrame, y_test: np.ndarray, seed: int) -> pd.DataFrame:
    X_imp = X_test.copy()
    y_imp = np.array(y_test).copy()
    if len(X_imp) > 800:
        idx = X_imp.sample(800, random_state=seed).index
        X_imp = X_imp.loc[idx]
        y_imp = pd.Series(y_imp, index=X_test.index).loc[idx].to_numpy()
    perm = permutation_importance(
        pipe,
        X_imp,
        y_imp,
        n_repeats=5,
        random_state=seed,
        scoring="roc_auc",
    )
    out = pd.DataFrame(
        {
            "Feature": X_imp.columns,
            "Importance": perm.importances_mean,
        }
    ).sort_values("Importance", ascending=False)
    return out


def default_scenario_row(X_ref: pd.DataFrame) -> pd.DataFrame:
    defaults = {}
    for col in X_ref.columns:
        if X_ref[col].dtype == "object" or str(X_ref[col].dtype).startswith("category"):
            mode = X_ref[col].dropna().mode()
            defaults[col] = mode.iloc[0] if not mode.empty else "Unknown"
        else:
            series = pd.to_numeric(X_ref[col], errors="coerce")
            defaults[col] = float(series.median()) if series.notna().any() else 0.0
    return pd.DataFrame([defaults])


def render_hero(meta: DataMeta, story: Dict, champion_name: str, champion_auc: float, threshold: float) -> None:
    overall_rate = story.get("overall_rate", float("nan"))
    summary_line = (
        f"The dashboard reframes the churn dataset as a retention decision tool. "
        f"It highlights where churn is concentrated, which customer signals move risk the most, "
        f"and how the champion model performs at an operational threshold of {threshold:.2f}."
    )
    st.markdown(
        f"""
        <div class="hero">
          <div class="eyebrow">Customer retention analytics</div>
          <h1>Customer churn risk and retention dashboard</h1>
          <p>{summary_line}</p>
          <div style="margin-top:12px;">
            <span class="pill">{meta.source_label}</span>
            <span class="pill">{meta.rows:,} customer records</span>
            <span class="pill">{overall_rate:.1%} observed churn rate</span>
            <span class="pill">{champion_name} champion model</span>
            <span class="pill">{champion_auc:.3f} ROC AUC</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ----------------------------
# Page sections
# ----------------------------
def executive_summary(
    df: pd.DataFrame,
    meta: DataMeta,
    story: Dict,
    suite: Dict,
    selected_model: str,
    selected_threshold: float,
) -> None:
    y_test = suite["y_test"].to_numpy()
    model_result = suite["results"][selected_model]
    proba = model_result["proba"]
    metrics = metrics_at_threshold(y_test, proba, selected_threshold)
    champion_auc = model_result["auc"]

    render_hero(meta, story, selected_model, champion_auc, selected_threshold)

    median_spend = (
        float(pd.to_numeric(df["total_spent"], errors="coerce").median())
        if "total_spent" in df.columns else float("nan")
    )
    median_login = (
        float(pd.to_numeric(df["LoginFrequency"], errors="coerce").median())
        if "LoginFrequency" in df.columns else float("nan")
    )
    unresolved_cases = (
        int(pd.to_numeric(df["unresolved_count"], errors="coerce").fillna(0).sum())
        if "unresolved_count" in df.columns else 0
    )

    render_metric_grid(
        [
            metric_card("Customer base", f"{len(df):,}", "Customer-level records available for analysis"),
            metric_card("Observed churn rate", f"{story['overall_rate']:.1%}", f"Target column: {meta.target_col}"),
            metric_card("Median customer spend", f"{median_spend:,.0f}" if np.isfinite(median_spend) else "Not available", "Customer-level spend after transaction aggregation"),
            metric_card("Median login frequency", f"{median_login:,.0f}" if np.isfinite(median_login) else "Not available", "Typical activity level across customers"),
            metric_card("Unresolved service cases", f"{unresolved_cases:,}", "Support burden carried into the churn view"),
            metric_card("Champion model ROC AUC", f"{champion_auc:.3f}", "Higher values indicate stronger ranking power"),
            metric_card("Precision at threshold", f"{metrics['precision']:.2f}", f"Threshold set to {selected_threshold:.2f}"),
            metric_card("Recall at threshold", f"{metrics['recall']:.2f}", "Share of churners successfully captured"),
        ]
    )

    left, right = st.columns([1.2, 1.0], gap="large")

    with left:
        panel_open(
            "Retention readout",
            "This section turns the prepared customer table into a concise business narrative."
        )
        bullets = []

        if "highest_segment" in story and "lowest_segment" in story:
            hi = story["highest_segment"]
            lo = story["lowest_segment"]
            bullets.append(
                f"The widest segment gap appears in {story['segment_col']}. "
                f"The highest-risk segment is {hi['Segment']} at {hi['Churn rate']:.1%}, "
                f"while the lowest-risk segment is {lo['Segment']} at {lo['Churn rate']:.1%}."
            )

        if "days_since_last_login_comparison" in story:
            comp = story["days_since_last_login_comparison"]
            bullets.append(
                f"Customers with less recent logins show higher churn risk: "
                f"{comp['positive_rate']:.1%} versus {comp['baseline_rate']:.1%}."
            )
        elif "days_since_last_txn_comparison" in story:
            comp = story["days_since_last_txn_comparison"]
            bullets.append(
                f"Customers with older transaction recency show higher churn risk: "
                f"{comp['positive_rate']:.1%} versus {comp['baseline_rate']:.1%}."
            )

        if "unresolved_count_comparison" in story:
            comp = story["unresolved_count_comparison"]
            bullets.append(
                f"Service friction matters. Customers with unresolved service cases churn at "
                f"{comp['positive_rate']:.1%} compared with {comp['baseline_rate']:.1%} for customers without unresolved cases."
            )

        bullets.append(
            f"At the current operating threshold of {selected_threshold:.2f}, the selected model delivers "
            f"{metrics['precision']:.2f} precision and {metrics['recall']:.2f} recall."
        )

        bullet_html = "<ul class='insight-list'>" + "".join(f"<li>{b}</li>" for b in bullets) + "</ul>"
        st.markdown(bullet_html, unsafe_allow_html=True)
        panel_close()

    with right:
        if "segment_table" in story:
            seg_table = story["segment_table"].copy()
            fig = plot_bar(seg_table, "Segment", "Churn rate", f"Churn rate by {story['segment_col']}")
            st.plotly_chart(fig, use_container_width=True, key="exec_segment_chart")
        else:
            panel_open("Segment contrast", "No categorical segment provided enough variation for a ranked churn comparison.")
            panel_close()

    c1, c2 = st.columns(2, gap="large")
    with c1:
        if "numeric_view" in story and story["numeric_view"] is not None:
            nv = story["numeric_view"].copy()
            fig = plot_bar(nv, "Bin", "Churn rate", f"Churn rate by {story['numeric_feature']} band")
            st.plotly_chart(fig, use_container_width=True, key="exec_numeric_band_chart")
    with c2:
        band_df = probability_band_table(proba, y_test)
        fig = plot_bar(band_df, "Band", "Observed churn rate", "Observed churn by predicted risk band")
        st.plotly_chart(fig, use_container_width=True, key="exec_probability_band_chart")

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    model_compare = pd.DataFrame(
        [
            {"Model": name, "ROC AUC": res["auc"]}
            for name, res in suite["results"].items()
        ]
    ).sort_values("ROC AUC", ascending=False)
    st.subheader("Model comparison snapshot")
    st.dataframe(model_compare, use_container_width=True, hide_index=True)


def data_insights(df: pd.DataFrame, target_col: str, story: Dict) -> None:
    st.markdown('<div class="section-title">1. Data-driven insights</div>', unsafe_allow_html=True)

    col1, col2 = st.columns([1.05, 1.0], gap="large")

    with col1:
        panel_open(
            "Observed churn patterns",
            "These insights come directly from the customer-level table rather than from model predictions."
        )
        lines = [f"Observed churn rate is {story['overall_rate']:.1%} across {len(df):,} customers."]
        if "highest_segment" in story:
            hi = story["highest_segment"]
            lo = story["lowest_segment"]
            lines.append(
                f"{story['segment_col']} shows the strongest segment contrast, ranging from "
                f"{lo['Churn rate']:.1%} to {hi['Churn rate']:.1%}."
            )
        if "numeric_feature" in story:
            direction = "higher" if story["numeric_corr"] > 0 else "lower"
            lines.append(
                f"{story['numeric_feature']} has the strongest linear relationship with churn in the available numeric fields. "
                f"Higher values are associated with {direction} churn risk."
            )
        if "complaint_count_comparison" in story:
            comp = story["complaint_count_comparison"]
            lines.append(
                f"Customers with complaint activity churn at {comp['positive_rate']:.1%}, "
                f"compared with {comp['baseline_rate']:.1%} for customers without complaints."
            )
        if "unresolved_count_comparison" in story:
            comp = story["unresolved_count_comparison"]
            lines.append(
                f"Customers carrying unresolved service issues churn at {comp['positive_rate']:.1%}, "
                f"which is materially above the {comp['baseline_rate']:.1%} baseline."
            )
        st.markdown(
            "<ul class='insight-list'>" + "".join(f"<li>{t}</li>" for t in lines) + "</ul>",
            unsafe_allow_html=True,
        )
        panel_close()

        numeric_cols = [
            c for c in df.columns
            if c != target_col and pd.to_numeric(df[c], errors="coerce").notna().mean() > 0.6
        ]
        if numeric_cols:
            numeric_choice = st.selectbox(
                "Numeric feature for churn-by-band view",
                options=numeric_cols,
                index=numeric_cols.index(story["numeric_feature"]) if "numeric_feature" in story and story["numeric_feature"] in numeric_cols else 0,
            )
            view = numeric_binned_view(df, target_col, numeric_choice, q=5)
            if view is not None:
                fig = plot_bar(view, "Bin", "Churn rate", f"Churn rate by {numeric_choice} band")
                st.plotly_chart(fig, use_container_width=True, key="data_numeric_band_chart")

    with col2:
        seg_candidates = [
            c for c in df.columns
            if c != target_col and (df[c].dtype == "object" or str(df[c].dtype).startswith("category"))
        ]
        if seg_candidates:
            default_seg = story["segment_col"] if "segment_col" in story and story["segment_col"] in seg_candidates else seg_candidates[0]
            seg_choice = st.selectbox("Segment for ranked churn view", seg_candidates, index=seg_candidates.index(default_seg))
            seg_view = segment_rate_table(df, target_col, seg_choice, top_n=15)
            st.plotly_chart(plot_bar(seg_view, "Segment", "Churn rate", f"Churn rate by {seg_choice}"), use_container_width=True, key="data_segment_chart")
            st.dataframe(seg_view, use_container_width=True, hide_index=True)

    st.subheader("Numeric summary")
    numeric_summary_cols = [
        c for c in ["Age", "LoginFrequency", "txn_count", "total_spent", "avg_spent", "unresolved_count", "complaint_count", "days_since_last_login", "days_since_last_txn"]
        if c in df.columns
    ]
    if numeric_summary_cols:
        desc = (
            df[numeric_summary_cols]
            .apply(pd.to_numeric, errors="coerce")
            .describe()
            .T.reset_index()
            .rename(columns={"index": "Feature"})
        )
        st.dataframe(desc, use_container_width=True, hide_index=True)
    else:
        st.info("No supported numeric summary fields were found.")


def model_insights(
    df: pd.DataFrame,
    suite: Dict,
    selected_model: str,
    selected_threshold: float,
    seed: int,
) -> None:
    st.markdown('<div class="section-title">2. Model-driven insights</div>', unsafe_allow_html=True)

    y_test = suite["y_test"].to_numpy()
    proba = suite["results"][selected_model]["proba"]
    pipe = suite["results"][selected_model]["pipeline"]
    metrics = metrics_at_threshold(y_test, proba, selected_threshold)

    model_compare = pd.DataFrame(
        [
            {"Model": name, "ROC AUC": res["auc"]}
            for name, res in suite["results"].items()
        ]
    ).sort_values("ROC AUC", ascending=False)

    c1, c2 = st.columns([0.95, 1.05], gap="large")

    with c1:
        panel_open(
            "Evaluation summary",
            "The model view focuses on ranking quality, operating-threshold trade-offs, and risk concentration."
        )
        text = [
            f"{selected_model} is the selected model for this view, with ROC AUC of {suite['results'][selected_model]['auc']:.3f}.",
            f"At the current threshold of {selected_threshold:.2f}, precision is {metrics['precision']:.2f}, recall is {metrics['recall']:.2f}, and F1 is {metrics['f1']:.2f}.",
            f"The recommended F1-optimised threshold on the holdout set is {optimal_f1_threshold(y_test, proba):.2f}.",
        ]
        st.markdown(
            "<ul class='insight-list'>" + "".join(f"<li>{t}</li>" for t in text) + "</ul>",
            unsafe_allow_html=True,
        )
        panel_close()
        st.dataframe(model_compare, use_container_width=True, hide_index=True)

    with c2:
        render_metric_grid(
            [
                metric_card("ROC AUC", f"{suite['results'][selected_model]['auc']:.3f}", "Ranking quality on the test split"),
                metric_card("Accuracy", f"{metrics['accuracy']:.2f}", "Share of correct predictions"),
                metric_card("Precision", f"{metrics['precision']:.2f}", "Share of flagged customers who actually churn"),
                metric_card("Recall", f"{metrics['recall']:.2f}", "Share of churners captured"),
            ]
        )

    g1, g2 = st.columns(2, gap="large")
    with g1:
        st.plotly_chart(plot_roc_pr(y_test, proba, "roc"), use_container_width=True, key="model_roc_chart")
    with g2:
        st.plotly_chart(plot_roc_pr(y_test, proba, "pr"), use_container_width=True, key="model_pr_chart")

    g3, g4 = st.columns(2, gap="large")
    with g3:
        st.plotly_chart(plot_confusion(metrics["confusion_matrix"]), use_container_width=True, key="model_confusion_chart")
    with g4:
        tt = threshold_table(y_test, proba)
        fig = px.line(tt, x="Threshold", y=["Precision", "Recall", "F1"], title="Threshold trade-offs")
        fig.update_layout(
            paper_bgcolor="white",
            plot_bgcolor="white",
            margin=dict(l=20, r=20, t=50, b=20),
            legend_title_text="",
        )
        st.plotly_chart(fig, use_container_width=True, key="model_threshold_tradeoff_chart")

    st.subheader("Probability bands")
    bands = probability_band_table(proba, y_test)
    st.dataframe(bands, use_container_width=True, hide_index=True)

    st.subheader("Feature importance")
    try:
        imp = compute_permutation_importance(pipe, suite["X_test"], y_test, seed)
        st.dataframe(imp.head(15), use_container_width=True, hide_index=True)
        if not imp.empty:
            top = imp.iloc[0]
            st.caption(
                f"Top feature by permutation importance: {top['Feature']} "
                f"(average ROC AUC decrease {float(top['Importance']):.4f} when shuffled)."
            )
    except Exception as exc:
        st.info(f"Feature importance could not be computed for the current configuration. Details: {exc}")

    st.subheader("Threshold score table")
    st.dataframe(threshold_table(y_test, proba), use_container_width=True, hide_index=True)


def scenario_studio(
    suite: Dict,
    selected_model: str,
    selected_threshold: float,
) -> None:
    st.subheader("Scenario studio")
    st.caption("Create a representative customer profile and estimate churn probability under the selected model.")

    X_train = suite["X_train"]
    pipe = suite["results"][selected_model]["pipeline"]
    default_row = default_scenario_row(X_train)
    scenario_row = default_row.copy()

    preferred_fields = [
        "Age",
        "Gender",
        "MaritalStatus",
        "IncomeLevel",
        "ServiceUsage",
        "LoginFrequency",
        "txn_count",
        "total_spent",
        "avg_spent",
        "days_since_last_txn",
        "days_since_last_login",
        "interaction_count",
        "unresolved_count",
        "complaint_count",
        "top_product_category",
    ]
    fields = [c for c in preferred_fields if c in X_train.columns]
    extra_fields = [c for c in X_train.columns if c not in fields]
    fields = fields + extra_fields[:4]

    st.markdown("Adjust the scenario inputs below. Fields not shown keep their typical baseline values from the training data.")

    cols = st.columns(2, gap="large")
    for i, col in enumerate(fields[:12]):
        with cols[i % 2]:
            series = X_train[col]
            if series.dtype == "object" or str(series.dtype).startswith("category"):
                opts = series.dropna().astype(str).unique().tolist()
                opts = sorted(opts)
                default_value = str(default_row.iloc[0][col])
                default_index = opts.index(default_value) if default_value in opts else 0
                value = st.selectbox(col, options=opts, index=default_index, key=f"scenario_{col}")
                scenario_row.at[0, col] = value
            else:
                numeric = pd.to_numeric(series, errors="coerce").dropna()
                default_value = float(default_row.iloc[0][col])
                min_v = float(numeric.min()) if not numeric.empty else 0.0
                max_v = float(numeric.max()) if not numeric.empty else max(default_value, 1.0)
                if np.isclose(min_v, max_v):
                    max_v = min_v + 1.0
                step = max((max_v - min_v) / 100, 1.0 if max_v - min_v > 10 else 0.1)
                value = st.number_input(
                    col,
                    min_value=float(min_v),
                    max_value=float(max_v),
                    value=float(np.clip(default_value, min_v, max_v)),
                    step=float(step),
                    key=f"scenario_{col}",
                )
                scenario_row.at[0, col] = value

    prob = float(pipe.predict_proba(scenario_row[X_train.columns])[:, 1][0])
    pred = int(prob >= selected_threshold)

    render_metric_grid(
        [
            metric_card("Predicted churn probability", f"{prob:.1%}", "Model-estimated risk for the selected profile"),
            metric_card("Risk band", probability_band(prob), "Band based on predicted churn probability"),
            metric_card("Predicted label", "Churn" if pred == 1 else "Active", f"Using threshold {selected_threshold:.2f}"),
            metric_card("Threshold gap", f"{prob - selected_threshold:+.2f}", "Positive values sit above the action threshold"),
        ]
    )

    out = scenario_row.copy()
    out["Predicted churn probability"] = prob
    out["Predicted label"] = "Churn" if pred == 1 else "Active"
    st.dataframe(out, use_container_width=True, hide_index=True)


def appendix(df: pd.DataFrame, meta: DataMeta, target_col: str, suite: Dict) -> None:
    st.subheader("Appendix")
    st.caption("Raw previews, data checks, and technical notes are kept here so the main dashboard stays insight-led.")

    a1, a2 = st.columns(2, gap="large")
    with a1:
        miss = (
            df.isna().mean()
            .sort_values(ascending=False)
            .reset_index()
        )
        miss.columns = ["Column", "Missing share"]
        st.markdown("**Column health**")
        st.dataframe(miss, use_container_width=True, hide_index=True)

    with a2:
        st.markdown("**Technical notes**")
        notes = [
            f"Target column: {target_col}",
            f"Workbook assembly detected: {'Yes' if meta.is_workbook else 'No'}",
            "Categorical features are imputed with the most frequent value and one-hot encoded.",
            "Numeric features are imputed with the median.",
            "Model comparison is run on the same train-test split for fairness.",
            "Feature importance is estimated with permutation importance on holdout data.",
        ]
        st.markdown(
            "<ul class='insight-list'>" + "".join(f"<li>{n}</li>" for n in notes) + "</ul>",
            unsafe_allow_html=True,
        )

    st.markdown("**Modeling table preview**")
    st.dataframe(df.head(200), use_container_width=True, hide_index=True)

    st.markdown("**Prediction sample from holdout set**")
    proba = suite["champion_proba"]
    y_test = suite["y_test"].to_numpy()
    holdout = suite["X_test"].copy()
    holdout["Predicted probability"] = proba
    holdout["Actual churn"] = y_test
    st.dataframe(holdout.head(100), use_container_width=True, hide_index=True)


# ----------------------------
# App
# ----------------------------
def main() -> None:
    st.set_page_config(
        page_title="Customer churn risk and retention dashboard",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_css()

    st.sidebar.title("Controls")

    st.sidebar.subheader("Data")
    use_upload = st.sidebar.toggle("Use uploaded file", value=False)
    uploaded = st.sidebar.file_uploader(
        "Upload a CSV or Excel file",
        type=["csv", "xlsx", "xls"],
        help="If the workbook includes the expected churn sheets, the app will assemble customer-level features automatically.",
    )

    try:
        df, meta = load_dataset(use_upload, uploaded)
    except Exception as exc:
        st.error("Data could not be loaded.")
        st.write(str(exc))
        return

    target_col = meta.target_col
    if df[target_col].nunique() < 2:
        st.error("The target column does not contain two classes, so churn modelling cannot proceed.")
        return

    st.sidebar.subheader("Model settings")
    selected_model = st.sidebar.selectbox("Model view", ["Logistic Regression", "Random Forest"], index=0)
    test_size = st.sidebar.slider("Test size", 0.15, 0.40, 0.25, 0.01)
    seed = st.sidebar.number_input("Random seed", min_value=0, max_value=9999, value=42, step=1)

    suite = train_model_suite(df, target_col, test_size=test_size, seed=int(seed))
    if selected_model not in suite["results"]:
        selected_model = suite["champion_name"]

    default_thr = optimal_f1_threshold(
        suite["y_test"].to_numpy(),
        suite["results"][selected_model]["proba"],
    )
    selected_threshold = st.sidebar.slider(
        "Operating threshold",
        0.10,
        0.90,
        float(round(default_thr, 2)),
        0.01,
    )

    story = compute_data_story(df, target_col)

    tabs = st.tabs(
        [
            "Executive Summary",
            "Data Insights",
            "Model Insights",
            "Scenario Studio",
            "Appendix",
        ]
    )

    with tabs[0]:
        executive_summary(df, meta, story, suite, selected_model, selected_threshold)
    with tabs[1]:
        data_insights(df, target_col, story)
    with tabs[2]:
        model_insights(df, suite, selected_model, selected_threshold, int(seed))
    with tabs[3]:
        scenario_studio(suite, selected_model, selected_threshold)
    with tabs[4]:
        appendix(df, meta, target_col, suite)


if __name__ == "__main__":
    main()
