# -*- coding: utf-8 -*-
"""
DSS - Churn Prediction khách hàng ngân hàng & tối ưu hóa ngân sách chăm sóc.
Giao diện: Modern Enterprise FinTech Dashboard (Plotly + Custom CSS).
Chạy:  streamlit run app.py
Yêu cầu cấu trúc:  ./data/Churn_Modelling.csv, ./models/rf_sigmoid_teacher_v1.joblib,
                   ./models/rf_threshold_teacher_v1.joblib
Thư viện: streamlit pandas numpy scipy scikit-learn xgboost shap plotly joblib openpyxl
"""
import io
import json
import hashlib
import time
import traceback
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp
from sklearn.model_selection import train_test_split

try:
    import shap
    SHAP_OK = True
except Exception:  # pragma: no cover
    SHAP_OK = False

# ----------------------------------------------------------------------------
# CẤU HÌNH CHUNG
# ----------------------------------------------------------------------------
st.set_page_config(page_title="DSS - Churn & Budget Optimization", page_icon="🏦", layout="wide")

_HERE = Path(__file__).resolve().parent
# Hỗ trợ đặt app.py ở thư mục gốc hoặc trong thư mục app/ (đường dẫn tương đối tới ./data, ./models)
BASE_DIR = _HERE if (_HERE / "data").exists() else _HERE.parent
DATA_PATH = BASE_DIR / "data" / "Churn_Modelling.csv"
# Dùng mô hình đã hiệu chuẩn cùng ngưỡng từ Phase 2 (đã sửa).
CALIBRATED_MODEL_PATH = BASE_DIR / "models" / "rf_sigmoid_teacher_v1.joblib"
MODEL_PATH = CALIBRATED_MODEL_PATH
THRESHOLD_PATH = BASE_DIR / "models" / "rf_threshold_teacher_v1.joblib"

NUMERIC_FEATURES = ["CreditScore", "Age", "Tenure", "Balance", "NumOfProducts", "EstimatedSalary"]
CATEGORICAL_FEATURES = ["Geography", "Gender"]
FEATURE_COLS = ["CreditScore", "Geography", "Gender", "Age", "Tenure", "Balance",
                "NumOfProducts", "HasCrCard", "IsActiveMember", "EstimatedSalary"]

# Kịch bản chăm sóc (theo notebook, chi phí tính bằng VNĐ / khách hàng)
CAMPAIGN_ACTIONS = {
    "Email": {"Cost": 5000, "E_mean": 0.15},
    "Call": {"Cost": 20000, "E_mean": 0.35},
    "Voucher": {"Cost": 50000, "E_mean": 0.65},
}
ACTION_NAMES = list(CAMPAIGN_ACTIONS.keys())
RANDOM_STATE = 42
SIMULATION_SEEDS = tuple(range(42, 72))
ACTION_CAPACITIES = {"Call": 100, "Voucher": 200}

TIER_VERY_HIGH, TIER_HIGH, TIER_SAFE = "Rất cao", "Cao", "An toàn"

# Bảng màu giao diện (đã sửa) (tên biến giữ nguyên để không ảnh hưởng logic/biểu đồ)
NAVY, SLATE = "#0A192F", "#475569"          # chữ chính / chữ phụ đậm (tương phản cao trên nền sáng)
EMERALD, ROSE, AMBER = "#10B981", "#EF4444", "#F59E0B"   # EMERALD = xanh dương chủ đạo (an toàn/thao tác chính)
BLUE, MUTED, GRID = "#0284C7", "#64748B", "#E2E8F0"
TEXT, SUBTLE, BG, CARD = "#1E293B", "#475569", "#F8F9FA", "#FFFFFF"
TIER_COLORS = {TIER_VERY_HIGH: ROSE, TIER_HIGH: AMBER, TIER_SAFE: EMERALD}
ACTION_COLORS = {"Email": BLUE, "Call": AMBER, "Voucher": EMERALD, "None": "#D2D2D7"}
FONT_STACK = "Plus Jakarta Sans, Segoe UI, sans-serif"
SHADOW = "0 4px 24px rgba(0,0,0,0.04)"

DISCLAIMER = ("SHAP chỉ giải thích mức độ đóng góp của các đặc trưng vào kết quả tính toán của mô hình "
              "học máy, không phản ánh nguyên nhân nhân quả thực tế ngoài đời và không bảo chứng một "
              "giải pháp can thiệp chắc chắn mang lại thành công.")

# Giao diện theo phạm vi container (đã sửa)
# Design system Vigilant Core từ frontend/DESIGN.md (đã sửa)
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');
#MainMenu, footer {display:none}
/* Không cho tải kết quả cũ khi widget đang khởi động lượt tính mới (đã sửa). */
.stApp[data-test-script-state="running"] .st-key-workspace [data-testid="stDownloadButton"] {visibility:hidden}

[data-testid="stAppViewContainer"]:has(.st-key-workspace) {background:#F8F9FA}
.st-key-workspace {font-family:'Plus Jakarta Sans','Segoe UI',sans-serif;color:#1E293B;font-variant-numeric:tabular-nums}
.st-key-workspace h1,.st-key-workspace h2,.st-key-workspace h3 {color:#0A192F;letter-spacing:-.025em}
.st-key-masthead {padding:12px 0 24px;border-bottom:1px solid #E2E8F0;margin-bottom:8px}
.st-key-masthead h1 {font-size:clamp(26px,3vw,40px);font-weight:700;max-width:800px;line-height:1.2}
.st-key-masthead p {color:#475569;font-size:14px;max-width:720px}
.st-key-masthead .eyebrow {color:#0284C7;font-size:11px;font-weight:700;letter-spacing:.08em;text-transform:uppercase}
.st-key-workspace [class*="st-key-card_"] {background:#fff;border:1px solid #E2E8F0;border-radius:16px;padding:24px;box-shadow:0 1px 3px #0a192f08,0 4px 16px -2px #0a192f0a;min-width:0}
.st-key-workspace [data-testid="stMetricLabel"] {color:#475569;font-size:12px}
.st-key-workspace [data-testid="stMetricValue"] {color:#0A192F;font-size:clamp(22px,2.5vw,32px);font-weight:700;font-variant-numeric:tabular-nums}
.st-key-workspace button {border-radius:8px}
.st-key-workspace button[kind="primary"] {background:#0A192F;color:white;border-color:#0A192F}
.st-key-workspace button:hover {border-color:#0284C7;box-shadow:0 4px 12px #0a192f14}
.st-key-workspace button:focus-visible {outline:2px solid #0284C7;outline-offset:2px}
.st-key-workspace input:focus {border-color:#0284C7;box-shadow:0 0 0 3px #0284c726}
/* Viền từng trường trong form dự báo (đã sửa) */
.st-key-card_prediction_form [data-testid="stNumberInputContainer"],
.st-key-card_prediction_form [data-baseweb="select"] > div {
    border:1px solid #94A3B8 !important;
    border-radius:8px;
    background:#F8FAFC;
    min-height:44px;
    transition:border-color .15s,box-shadow .15s;
}
.st-key-card_prediction_form [data-testid="stNumberInputContainer"]:hover,
.st-key-card_prediction_form [data-baseweb="select"] > div:hover {
    border-color:#475569 !important;
}
.st-key-card_prediction_form [data-testid="stNumberInputContainer"]:focus-within,
.st-key-card_prediction_form [data-baseweb="select"] > div:focus-within {
    border-color:#0284C7 !important;
    box-shadow:0 0 0 3px #0284C726;
    background:#FFFFFF;
}
.st-key-card_prediction_form [data-testid="stNumberInputContainer"] input {
    background:transparent;
    box-shadow:none;
}
.st-key-card_prediction_form [data-testid="stNumberInputContainer"] button {
    border-left:1px solid #CBD5E1;
    border-radius:0;
}
[data-testid="stSidebar"]:has(.st-key-sidebar_brand) {background:#0D1C32;width:260px}
[data-testid="stSidebar"]:has(.st-key-sidebar_brand) p,
[data-testid="stSidebar"]:has(.st-key-sidebar_brand) label,
[data-testid="stSidebar"]:has(.st-key-sidebar_brand) h2,
[data-testid="stSidebar"]:has(.st-key-sidebar_brand) [data-testid="stMetricValue"] {color:#ECF1FF}
.st-key-sidebar_brand {padding:12px 0 24px;border-bottom:1px solid #26374e}
.st-key-sidebar_brand .brand {color:white;font-size:23px;font-weight:700;letter-spacing:-.04em}
.st-key-sidebar_brand .tagline {color:#94A3B8;font-size:11px}
.st-key-sidebar_settings {padding:24px 0}
.st-key-shap_notice {border:1px solid #FDE68A;border-left:4px solid #F59E0B;border-radius:12px;padding:20px;background:#FFFBEB;color:#92400E}
.st-key-workspace .pill {display:inline-flex;align-items:center;gap:6px;padding:4px 8px;border-radius:9999px;font-size:12px;font-weight:700;white-space:nowrap;border:1px solid}
.st-key-workspace .pill .dot {width:6px;height:6px;border-radius:50%;background:currentColor}
.st-key-workspace .pill-rose {color:#991B1B;background:#FEF2F2;border-color:#FECACA}
.st-key-workspace .pill-amber {color:#92400E;background:#FFFBEB;border-color:#FDE68A}
.st-key-workspace .pill-green {color:#065F46;background:#ECFDF5;border-color:#A7F3D0}
.st-key-workspace .table-scroll {overflow:auto;max-height:520px}
.st-key-workspace .decision-table {width:100%;border-collapse:collapse;font-size:13px;text-align:left;font-variant-numeric:tabular-nums}
.st-key-workspace .decision-table th {background:#F0F3FF;color:#475569;font-size:11px;text-transform:uppercase;padding:16px;position:sticky;top:0}
.st-key-workspace .decision-table td {padding:16px;border-bottom:1px solid #E2E8F0;white-space:nowrap}
.st-key-workspace .decision-table tbody tr:hover {background:#F8F9FA}
@media(max-width:768px) {.st-key-workspace [class*="st-key-card_"] {padding:16px}}
@media(max-width:1024px) {
 .st-key-workspace [data-testid="stHorizontalBlock"] {flex-wrap:wrap}
 .st-key-workspace [data-testid="stColumn"] {min-width:min(100%,260px)!important;flex:1 1 260px!important}
}
/* Menu radio SPA theo template Vigilant Core (đã sửa) */
.st-key-sidebar_navigation [role="radiogroup"] {gap:6px}
.st-key-sidebar_navigation [data-testid="stRadio"] label {
    padding:12px 14px;border-radius:8px;border:1px solid transparent;
    width:100%;margin:0;transition:background .15s,border-color .15s;
}
.st-key-sidebar_navigation [data-testid="stRadio"] label p {
    color:#B9C7E4;font-size:13px;font-weight:500;
}
.st-key-sidebar_navigation [data-testid="stRadio"] label:hover {background:#172C46}
.st-key-sidebar_navigation [data-testid="stRadio"] label:has(input:checked) {
    background:#006398;border-color:#0284C7;
}
.st-key-sidebar_navigation [data-testid="stRadio"] label:has(input:checked) p {
    color:#FFFFFF;font-weight:700;
}
.st-key-sidebar_navigation [data-testid="stRadio"] label:focus-within {
    outline:2px solid #5BB8FE;outline-offset:2px;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# NẠP TÀI NGUYÊN (CACHE)
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Đang tải mô hình...")
def load_model_assets():
    """Tải Pipeline (ColumnTransformer + RandomForestClassifier) và ngưỡng tối ưu."""
    deployment = json.loads((BASE_DIR / "models/deployment_rf_v1.json").read_text(encoding="utf-8"))
    for path, key in [(MODEL_PATH, "model_sha256"), (THRESHOLD_PATH, "threshold_sha256")]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != deployment[key]:
            raise ValueError("Artifact/ngưỡng không khớp deployment RF đã khóa.")
    pipeline = joblib.load(MODEL_PATH)
    threshold = float(np.asarray(joblib.load(THRESHOLD_PATH)).reshape(-1)[0])
    if getattr(pipeline, "method", None) != "sigmoid" or not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Cần mô hình sigmoid và ngưỡng hợp lệ cùng phiên bản; không dùng core thay thế.")
    prep, tree = get_tree_and_prep(pipeline)
    if tree.__class__.__name__ != "RandomForestClassifier" or not np.array_equal(pipeline.classes_, [0, 1]):
        raise ValueError("Deployment cần RandomForest lớp [0,1].")
    if list(pipeline.feature_names_in_) != FEATURE_COLS or threshold != deployment["threshold"]:
        raise ValueError("Schema/ngưỡng khác decision lock.")
    return pipeline, threshold


@st.cache_data(show_spinner="Đang nạp dữ liệu...")
def load_data() -> pd.DataFrame:
    """Nạp dữ liệu gốc khách hàng."""
    return pd.read_csv(DATA_PATH)


def get_tree_and_prep(pipeline):
    # Hỗ trợ Pipeline và bộ hiệu chuẩn bao ngoài Pipeline (đã sửa).
    if hasattr(pipeline, "calibrated_classifiers_"):
        pipeline = pipeline.calibrated_classifiers_[0].estimator
    if not hasattr(pipeline, "named_steps") and hasattr(pipeline, "estimator"):
        pipeline = pipeline.estimator
    return pipeline.named_steps["preprocessor"], pipeline.named_steps["classifier"]


def predict_proba_df(pipeline, df_features: pd.DataFrame) -> np.ndarray:
    """Đẩy dữ liệu thô trực tiếp qua Pipeline để lấy xác suất rời bỏ (lớp 1)."""
    validate_prediction_input(df_features)
    probability = pipeline.predict_proba(df_features[FEATURE_COLS])[:, 1]
    if not np.isfinite(probability).all() or ((probability < 0) | (probability > 1)).any():
        raise ValueError("Xác suất dự báo không hợp lệ.")
    return probability


def validate_prediction_input(data: pd.DataFrame):
    missing = [c for c in FEATURE_COLS if c not in data]
    if missing:
        raise ValueError("File thiếu các cột: " + ", ".join(missing))
    if data.empty or data[FEATURE_COLS].isna().any().any():
        raise ValueError("Không còn dữ liệu hợp lệ để dự báo hoặc có giá trị thiếu.")
    limits = {"CreditScore": (300, 900), "Age": (18, 100), "Tenure": (0, 10),
              "Balance": (0, 1_000_000), "NumOfProducts": (1, 4),
              "EstimatedSalary": (0, 1_000_000), "HasCrCard": (0, 1), "IsActiveMember": (0, 1)}
    integers = {"CreditScore", "Age", "Tenure", "NumOfProducts", "HasCrCard", "IsActiveMember"}
    for col, (low, high) in limits.items():
        values = pd.to_numeric(data[col], errors="raise").to_numpy(dtype=float)
        if not np.isfinite(values).all() or ((values < low) | (values > high)).any():
            raise ValueError(f"{col}: giá trị phải hữu hạn trong [{low}, {high}].")
        if col in integers and (values != np.floor(values)).any():
            raise ValueError(f"{col}: cần số nguyên.")
    if "CustomerId" in data and data.CustomerId.duplicated().any():
        raise ValueError("CustomerId trùng; cần khóa khách hàng duy nhất để đối chiếu kết quả.")


def classify_risk(prob: np.ndarray, threshold: float, very_high_cut: float) -> np.ndarray:
    """Phân tầng rủi ro dựa trên ngưỡng tối ưu."""
    prob = np.asarray(prob)
    return np.where(prob >= very_high_cut, TIER_VERY_HIGH,
                    np.where(prob >= threshold, TIER_HIGH, TIER_SAFE))


def very_high_cutoff(threshold: float) -> float:
    """Ngưỡng 'Rất cao' = điểm giữa của ngưỡng tối ưu và 1.0."""
    return threshold + (1.0 - threshold) / 2.0


def fmt_vnd(x: float) -> str:
    return f"{x:,.0f}"


# ----------------------------------------------------------------------------
# XÂY DỰNG TẬP KHÁCH HÀNG CẦN CHĂM SÓC (THEO NOTEBOOK)
# ----------------------------------------------------------------------------
def _minmax(s: pd.Series) -> pd.Series:
    rng = s.max() - s.min()
    if rng == 0 or pd.isna(rng):
        return pd.Series(np.zeros(len(s)), index=s.index)
    return (s - s.min()) / rng


@st.cache_data(show_spinner="Đang xác định nhóm khách hàng nguy cơ cao...")
def build_population(scope: str) -> pd.DataFrame:
    """Canonical 70/15/15 scope; fixed Train proxy and full-population E draws."""
    if scope not in {"test", "all"}:
        raise ValueError("Phạm vi phải là test hoặc all.")
    return canonical_population().loc[canonical_split()[2] if scope == "test" else slice(None)].copy()


@st.cache_data
def canonical_split():
    raw = load_data()
    train, holdout = train_test_split(raw.index, test_size=.3, stratify=raw.Exited, random_state=42)
    val, test = train_test_split(holdout, test_size=.5, stratify=raw.loc[holdout, "Exited"], random_state=42)
    return train, val, test


@st.cache_data
def canonical_population():
    raw = load_data()
    pipeline, _ = load_model_assets()
    pop = raw[FEATURE_COLS].copy()
    pop["Churn_Probability"] = predict_proba_df(pipeline, pop)
    pop["CustomerId"] = raw.CustomerId
    train, _, _ = canonical_split()
    cols = ["Balance", "NumOfProducts", "IsActiveMember", "Tenure"]
    minimum = raw.loc[train, cols].min()
    span = raw.loc[train, cols].max() - minimum
    # Constant Train columns map to zero; no population-dependent normalization.
    u = ((raw[cols] - minimum) / span.replace(0, 1)).clip(0, 1)
    u.loc[:, span == 0] = 0
    pop["Customer_Value_Vi"] = 100 * (u.to_numpy() @ np.array([.5, .2, .2, .1]))
    alpha = np.array([CAMPAIGN_ACTIONS[a]["E_mean"] * 10 for a in ACTION_NAMES])
    samples = np.stack([np.random.default_rng(seed).beta(alpha, 10-alpha, size=(len(raw), 3))
                        for seed in SIMULATION_SEEDS])
    for j, action in enumerate(ACTION_NAMES):
        pop[f"E_{action}"] = samples.mean(axis=0)[:, j]
    return pop


# ----------------------------------------------------------------------------
# LÕI TỐI ƯU: scipy.optimize.milp (HiGHS) - KHÔNG DÙNG PuLP
# ----------------------------------------------------------------------------
def _gain_matrix(df_data: pd.DataFrame) -> np.ndarray:
    """Ma trận Z_ij = Prob_i * V_i * E_ij (n_khách x n_phương án)."""
    base = (df_data["Churn_Probability"].values * df_data["Customer_Value_Vi"].values)[:, None]
    E = np.column_stack([df_data[f"E_{a}"].values for a in ACTION_NAMES])
    return base * E


def solve_ilp(df_data: pd.DataFrame, budget_val: float):
    result = solve_ilp_details(df_data, budget_val)
    return result["z"], result["chosen"]


def optimization_inputs(df_data, budget_val):
    budget_val = float(budget_val)
    if not np.isfinite(budget_val) or budget_val < 0:
        raise ValueError("Ngân sách phải hữu hạn và không âm.")
    costs = np.array([CAMPAIGN_ACTIONS[a]["Cost"] for a in ACTION_NAMES], dtype=float)
    limits = np.array([ACTION_CAPACITIES.get(a, len(df_data)) for a in ACTION_NAMES], dtype=float)
    if not np.isfinite(costs).all() or (costs <= 0).any() or (costs != np.floor(costs)).any():
        raise ValueError("Chi phí phải là số nguyên VNĐ dương.")
    if not np.isfinite(limits).all() or (limits < 0).any() or (limits != np.floor(limits)).any():
        raise ValueError("Capacity phải là số nguyên không âm.")
    p = df_data.Churn_Probability.to_numpy(dtype=float)
    v = df_data.Customer_Value_Vi.to_numpy(dtype=float)
    e = df_data[[f"E_{a}" for a in ACTION_NAMES]].to_numpy(dtype=float)
    if (not all(np.isfinite(a).all() for a in [p,v,e]) or
            ((p < 0) | (p > 1)).any() or (v < 0).any() or ((e < 0) | (e > 1)).any()):
        raise ValueError("P, V, E không hợp lệ: cần hữu hạn, P/E trong [0,1], V không âm.")
    gain = p[:, None] * v[:, None] * e
    if not np.isfinite(gain).all():
        raise ValueError("Gain không hữu hạn.")
    return budget_val, costs.astype(np.int64), limits.astype(np.int64), gain


def validate_allocation(raw_x, gain, costs, limits, budget):
    x = np.asarray(raw_x, dtype=float)
    if x.size != gain.size or not np.isfinite(x).all():
        raise RuntimeError("Nghiệm không đúng kích thước hoặc không hữu hạn.")
    x = x.reshape(gain.shape)
    if (np.abs(x-np.rint(x)) > 1e-6).any() or (x < -1e-6).any() or (x > 1+1e-6).any():
        raise RuntimeError("Nghiệm không nhị phân trong tolerance 1e-6.")
    x = np.rint(x).astype(np.int64)
    counts = x.sum(axis=0)
    spent = int(counts @ costs)
    if (x.sum(axis=1) > 1).any() or (counts > limits).any() or spent > budget:
        raise RuntimeError("Nghiệm vi phạm ngân sách, capacity hoặc mỗi KH tối đa một hành động.")
    chosen = np.where(x.sum(axis=1) > 0, x.argmax(axis=1), -1)
    return float((x * gain).sum()), chosen, spent, counts


def solve_ilp_details(df_data, budget_val):
    budget, costs, limits, gain = optimization_inputs(df_data, budget_val)
    n, m = gain.shape
    if not n:
        return dict(z=0., chosen=np.array([],dtype=int), status=0, message="Empty population", optimal=True,
                    mip_gap=0., cost=0, counts=[0]*m, seconds=0.)
    # Three nonzeros per variable: budget, one-customer, one-action capacity.
    A = sparse.vstack([
        sparse.csr_matrix(np.tile(costs, n).reshape(1,-1)),
        sparse.kron(sparse.eye(n,format="csr"), np.ones((1,m)),format="csr"),
        sparse.kron(np.ones((1,n)), sparse.eye(m,format="csr"),format="csr")],format="csr")
    upper = np.r_[budget, np.ones(n), limits]
    start = time.perf_counter()
    res = milp(c=-gain.ravel(), integrality=np.ones(n*m), bounds=Bounds(0,1),
               constraints=LinearConstraint(A, np.zeros(n+1+m), upper),
               options={"time_limit":120, "presolve":True, "mip_rel_gap":0.0})
    if res.x is None or res.status not in (0,1):
        raise RuntimeError(f"Solver status={res.status}: {res.message}; không có kế hoạch được chấp nhận.")
    z, chosen, spent, counts = validate_allocation(res.x, gain, costs, limits, budget)
    if res.fun is None or not np.isclose(z,-res.fun,rtol=1e-7,atol=1e-8):
        raise RuntimeError("Giá trị mục tiêu solver không khớp nghiệm kiểm tra độc lập.")
    optimal = bool(res.status == 0 and res.success)
    gap = getattr(res,"mip_gap",None)
    return dict(z=z, chosen=chosen, status=int(res.status), message=str(res.message), optimal=optimal,
                mip_gap=float(gap) if gap is not None and np.isfinite(gap) else None,
                cost=spent, counts=counts.tolist(), seconds=time.perf_counter()-start)


@st.cache_data(show_spinner="HiGHS đang giải bài toán ILP...")
def solve_ilp_cached(df_data: pd.DataFrame, budget_val: float):
    return solve_ilp_details(df_data, budget_val)


def simulate_highest_risk(df_data: pd.DataFrame, budget_val: float) -> float:
    return allocate_baseline(df_data, budget_val, "Highest Risk")[0]


def allocate_baseline(df_data, budget_val, strategy, seed=42):
    budget, costs, limits, gain = optimization_inputs(df_data,budget_val)
    n,m = gain.shape
    if strategy == "Heuristic":
        order = np.argsort(-(gain/costs).ravel(), kind="stable")
    elif strategy == "Highest Risk":
        order = np.array([i*m+j for i in np.argsort(-df_data.Churn_Probability.to_numpy(),kind="stable")
                          for j in np.argsort(-gain[i],kind="stable")], dtype=int)
    elif strategy == "Random":
        order = np.random.default_rng(seed).permutation(n*m)
    else:
        raise ValueError("Chiến lược không hợp lệ.")
    chosen = np.full(n,-1,dtype=int)
    counts = np.zeros(m,dtype=int)
    spent = 0
    for k in order:
        i,j = divmod(int(k),m)
        if chosen[i] < 0 and gain[i,j] > 0 and counts[j] < limits[j] and spent+costs[j] <= budget:
            chosen[i]=j;counts[j]+=1;spent+=int(costs[j])
    x = np.zeros((n,m))
    valid = np.flatnonzero(chosen>=0)
    x[valid,chosen[valid]]=1
    if n:
        z,chosen,_,_ = validate_allocation(x,gain,costs,limits,budget)
    else:
        z=0.
    return z,chosen


def simulate_random_allocation(df_data: pd.DataFrame, budget_val: float, n_runs: int = 30) -> float:
    if n_runs != len(SIMULATION_SEEDS):
        raise ValueError("Đối chiếu chuẩn cần đủ 30 seed 42–71.")
    return float(np.mean([allocate_baseline(df_data,budget_val,"Random",s)[0] for s in SIMULATION_SEEDS]))


@st.cache_data(show_spinner="Đang so sánh các chiến lược...")
def scenario_table(df_data: pd.DataFrame, budgets_million: tuple) -> pd.DataFrame:
    rows = []
    for b in budgets_million:
        bv = b * 1_000_000
        result = solve_ilp_details(df_data, bv)
        rows.append({
            "Ngân sách (triệu VNĐ)": b,
            "ILP Optimization": result["z"],
            "Heuristic": allocate_baseline(df_data,bv,"Heuristic")[0],
            "Highest Risk Priority": simulate_highest_risk(df_data, bv),
            "Random Allocation": simulate_random_allocation(df_data, bv),
            "Solver_Status": result["status"], "Certified_Optimal": result["optimal"],
            "MIP_Gap": result["mip_gap"], "Solver_Message": result["message"],
        })
    return pd.DataFrame(rows)


def to_excel_bytes(df: pd.DataFrame, summary: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Phan_bo_ngan_sach", index=False)
        summary.to_excel(writer, sheet_name="Tong_hop", index=False)
    return buf.getvalue()


def campaign_metadata(pop, budget, result):
    """Sidecar shared by CSV and Excel exports; probability model is never refit."""
    _, threshold = load_model_assets()
    return {
        "scope": "all_simulation" if set(pop.index)==set(load_data().index) else "test_independent",
        "customer_count":len(pop), "budget_VND":budget, "objective_unit":"proxy_points",
        "model":MODEL_PATH.name, "model_sha256":hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest(),
        "threshold":threshold, "threshold_sha256":hashlib.sha256(THRESHOLD_PATH.read_bytes()).hexdigest(),
        "engine_version":"rf_sigmoid_teacher_v1", "SHAP_unit":"RF base class1 probability",
        "calibration":"sigmoid; calibration750 separate from selection750 (Validation)",
        "V":"100*(.50*Balance+.20*NumOfProducts+.20*IsActiveMember+.10*Tenure); Train MinMax clip[0,1]",
        "E":"Beta(10*mu,10*(1-mu)), mu=[.15,.35,.65]; mean over seeds; full data row order",
        "seeds":list(SIMULATION_SEEDS), "costs_VND":{a:CAMPAIGN_ACTIONS[a]['Cost'] for a in ACTION_NAMES},
        "capacities":{a:ACTION_CAPACITIES.get(a,len(pop)) for a in ACTION_NAMES},
        "solver":{k:v for k,v in result.items() if k!='chosen'} if result is not None else None,
        "limitations":"V/E/cost assumptions not field-validated; churn probability is not treatment response; no monetary ROI",
    }


# ----------------------------------------------------------------------------
# SHAP
# ----------------------------------------------------------------------------
def feature_names_from_prep(prep) -> list:
    try:
        return [n.split("__", 1)[-1] for n in prep.get_feature_names_out()]
    except Exception:
        cat_names = prep.named_transformers_["cat"].get_feature_names_out(CATEGORICAL_FEATURES).tolist()
        return NUMERIC_FEATURES + cat_names + ["HasCrCard", "IsActiveMember"]


@st.cache_data(show_spinner="Đang tính SHAP values (TreeExplainer)...")
def compute_shap(n_samples: int):
    pipeline, _ = load_model_assets()
    prep, tree = get_tree_and_prep(pipeline)
    raw = load_data()
    test = raw.loc[canonical_split()[2], FEATURE_COLS]
    sample = test.sample(n=min(n_samples, len(test)), random_state=RANDOM_STATE)
    Xt = prep.transform(sample)
    if sparse.issparse(Xt):
        Xt = Xt.toarray()
    names = feature_names_from_prep(prep)
    X_df = pd.DataFrame(np.asarray(Xt, dtype=float), columns=names, index=sample.index)
    explainer = shap.TreeExplainer(tree)
    raw_values = np.asarray(explainer.shap_values(X_df))
    values = raw_values[:, :, 1]
    base = float(np.asarray(explainer.expected_value)[1])
    np.testing.assert_allclose(base + values.sum(axis=1), tree.predict_proba(X_df.to_numpy())[:, 1], rtol=1e-6, atol=1e-7)
    return sample, X_df, values, base


# ----------------------------------------------------------------------------
# TIỆN ÍCH GIAO DIỆN (PLOTLY)
# ----------------------------------------------------------------------------
def style_fig(fig: go.Figure, title: str = "", height: int = 380) -> go.Figure:
    """Áp dụng theme tối giản thống nhất cho mọi biểu đồ Plotly (chữ tối trên nền trắng)."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color=TEXT, family=FONT_STACK), x=0.02),
        font=dict(family=FONT_STACK, color=TEXT, size=12),
        paper_bgcolor=CARD, plot_bgcolor=CARD, height=height,
        # Khoảng lề đủ cho nhãn trục và chú giải (đã sửa).
        margin=dict(l=90, r=35, t=35, b=90),
        hoverlabel=dict(bgcolor=CARD, font_color=TEXT, bordercolor=GRID, font_family=FONT_STACK),
        legend=dict(orientation="h", yanchor="top", y=-0.28, xanchor="left", x=0,
                    font=dict(color=TEXT), bgcolor="rgba(0,0,0,0)"),
    )
    axis_common = dict(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID, showline=False,
                       tickfont=dict(color=SLATE, size=11), title_font=dict(color=SUBTLE, size=12),
                       automargin=True, title_standoff=24)
    fig.update_xaxes(**axis_common)
    fig.update_yaxes(**axis_common)
    return fig


# Giao diện (đã sửa)
def show_plot(key: str, fig: go.Figure):
    # Tiêu đề ngoài SVG và bố trí nhãn cho mọi card biểu đồ (đã sửa).
    chart_title = fig.layout.title.text
    # Tiêu đề HTML trong card tránh bị cắt bởi viewport SVG Plotly (đã sửa).
    shap_titles = {
        "card_chart_4": "Beeswarm – mức độ & xu hướng đóng góp",
        "card_chart_5": "Waterfall – đóng góp của từng đặc trưng",
        "card_chart_6": "Tầm quan trọng trung bình |SHAP|",
    }
    # Chừa không gian cho nhãn và tiêu đề các biểu đồ SHAP (đã sửa).
    if key in {"card_chart_4", "card_chart_5", "card_chart_6"}:
        waterfall = key == "card_chart_5"
        fig.update_layout(
            margin=dict(l=240 if waterfall else 150,
                        r=90 if key == "card_chart_4" else 40, t=90, b=90),
            height=540 if waterfall else 520,
        )
        fig.update_xaxes(automargin=True, title_standoff=24,
                         tickfont=dict(size=11), title_font=dict(size=12))
        fig.update_yaxes(automargin=True, tickfont=dict(size=11),
                         ticklabelstandoff=8)
        if key == "card_chart_4":
            fig.update_xaxes(title_text="SHAP value (xác suất RF cơ sở)")
            fig.update_traces(marker_colorbar=dict(
                title=dict(text="Giá trị<br>đặc trưng", font=dict(size=11)),
                tickfont=dict(size=10), x=1.02,
            ), selector=dict(type="scatter"))
    with st.container(key=key):
        if key in shap_titles:
            st.markdown(f"**{shap_titles[key]}**")
            if key == "card_chart_5":
                st.caption("Đỏ: tăng nguy cơ · Xanh: giảm nguy cơ")
            fig.update_layout(title=None, margin=dict(t=30))
        else:
            if chart_title:
                st.markdown(f"**{chart_title}**")
            fig.update_layout(title=None, height=max(fig.layout.height or 380, 420))
            if any(trace.type == "pie" for trace in fig.data):
                fig.update_layout(margin=dict(l=35, r=35, t=20, b=100),
                                  legend=dict(y=-0.12))
                fig.update_traces(textposition="inside", textinfo="percent",
                                  selector=dict(type="pie"))
                fig.update_layout(uniformtext=dict(minsize=10, mode="hide"))
            if any(trace.type == "heatmap" for trace in fig.data):
                fig.update_layout(height=600, margin=dict(l=150, r=70, t=30, b=170))
                fig.update_xaxes(tickangle=-55, tickfont=dict(size=10), automargin=True)
                fig.update_yaxes(tickfont=dict(size=10), automargin=True)
        st.plotly_chart(fig, use_container_width=True, theme=None, config={"displaylogo": False})


def rate_bar(df: pd.DataFrame, col: str, title: str) -> go.Figure:
    g = df.groupby(col)["Exited"].agg(["mean", "count", "sum"]).reset_index()
    g["rate"] = g["mean"] * 100
    g[col] = g[col].astype(str)
    fig = go.Figure(go.Bar(
        x=g[col], y=g["rate"], marker_color=ROSE, text=[f"{v:.1f}%" for v in g["rate"]],
        textposition="outside", customdata=np.stack([g["count"], g["sum"]], axis=-1),
        hovertemplate="<b>%{x}</b><br>Tỷ lệ rời bỏ: %{y:.2f}%<br>Số KH: %{customdata[0]:,}"
                      "<br>Số KH rời bỏ: %{customdata[1]:,}<extra></extra>"))
    fig.update_yaxes(title="Tỷ lệ rời bỏ (%)", range=[0, max(g["rate"].max() * 1.25, 1)])
    fig.update_xaxes(title=col, type="category")
    return style_fig(fig, title, 340)


def pill(tier: str) -> str:
    cls = {TIER_VERY_HIGH: "pill-rose", TIER_HIGH: "pill-amber", TIER_SAFE: "pill-green"}[tier]
    return f"<span class='pill {cls}'><span class='dot'></span>{tier}</span>"


# ----------------------------------------------------------------------------
# TAB 1
# ----------------------------------------------------------------------------
# Bảng quyết định với status pills và card riêng (mới).
def show_data_card(key: str, data, **kwargs):
    with st.container(key=key):
        if isinstance(data, pd.DataFrame) and "Risk_Tier" in data.columns:
            page_size = 20
            pages = max(1, (len(data) + page_size - 1) // page_size)
            page = st.number_input("Trang dữ liệu", 1, pages, 1, key=f"{key}_page")
            visible = data.iloc[(page - 1) * page_size:page * page_size]
            table = visible.to_html(index=False, escape=True, classes="decision-table", border=0)
            for tier in (TIER_VERY_HIGH, TIER_HIGH, TIER_SAFE):
                table = table.replace(f"<td>{tier}</td>", f"<td>{pill(tier)}</td>")
            st.markdown(f'<div class="table-scroll">{table}</div>', unsafe_allow_html=True)
            st.caption(f"{len(data):,} khách hàng · {page_size} dòng mỗi trang")
        else:
            st.dataframe(data, **kwargs)


# Giao diện (đã sửa)
def render_tab_dashboard(df: pd.DataFrame):
    st.subheader("Executive Dashboard")
    total = len(df)
    churned = int(df["Exited"].sum())
    churn_rate = churned / total * 100
    total_bal = df["Balance"].sum()
    churn_bal = df.loc[df["Exited"] == 1, "Balance"].sum()

    c1, c2, c3, c4 = st.columns(4)
    c1.container(key="card_metric_373").metric("Tổng số khách hàng", f"{total:,}")
    c2.container(key="card_metric_374").metric("Tỷ lệ rời bỏ", f"{churn_rate:.2f}%", f"{churned:,} khách hàng", delta_color="off")
    c3.container(key="card_metric_375").metric("Tổng số dư", f"{total_bal/1e6:,.1f} triệu")
    c4.container(key="card_metric_376").metric("Số dư của KH rời bỏ", f"{churn_bal/1e6:,.1f} triệu",
              f"{churn_bal/total_bal*100:.1f}% tổng số dư", delta_color="off")
    c5, c6, c7, c8 = st.columns(4)
    c5.container(key="card_metric_379").metric("Số dư trung bình", f"{df['Balance'].mean():,.0f}")
    c6.container(key="card_metric_380").metric("Tuổi trung bình", f"{df['Age'].mean():.1f}")
    c7.container(key="card_metric_381").metric("Tỷ lệ thành viên tích cực", f"{df['IsActiveMember'].mean()*100:.1f}%")
    c8.container(key="card_metric_382").metric("Điểm tín dụng TB", f"{df['CreditScore'].mean():.0f}")

    st.write("")
    status_map = {0: "Không rời bỏ", 1: "Rời bỏ"}
    color_map = {"Không rời bỏ": BLUE, "Rời bỏ": ROSE}
    dfp = df.assign(Status=df["Exited"].map(status_map))

    col1, col2 = st.columns(2)
    with col1:
        counts = dfp["Status"].value_counts().reindex(["Không rời bỏ", "Rời bỏ"])
        fig = go.Figure(go.Pie(labels=counts.index, values=counts.values, hole=0.62,
                               marker=dict(colors=[BLUE, ROSE], line=dict(color="#fff", width=2)),
                               textinfo="percent", sort=False,
                               hovertemplate="<b>%{label}</b><br>%{value:,} KH (%{percent})<extra></extra>"))
        fig.add_annotation(text=f"<b>{churn_rate:.1f}%</b><br>rời bỏ", showarrow=False,
                           font=dict(size=18, color=NAVY))
        show_plot("card_chart_16", style_fig(fig, "Phân phối biến mục tiêu (Exited)", 340))
    with col2:
        show_plot("card_chart_15", rate_bar(df, "Geography", "Tỷ lệ rời bỏ theo khu vực"))

    col3, col4 = st.columns(2)
    with col3:
        show_plot("card_chart_14", rate_bar(df, "Gender", "Tỷ lệ rời bỏ theo giới tính"))
    with col4:
        show_plot("card_chart_13", rate_bar(df, "NumOfProducts", "Tỷ lệ rời bỏ theo số sản phẩm"))

    col5, col6 = st.columns(2)
    with col5:
        fig = px.histogram(dfp, x="Age", color="Status", nbins=30, barmode="stack",
                           color_discrete_map=color_map,
                           category_orders={"Status": ["Không rời bỏ", "Rời bỏ"]})
        fig.update_layout(legend_title_text="")
        fig.update_yaxes(title="Số khách hàng")
        show_plot("card_chart_12", style_fig(fig, "Phân phối tuổi theo trạng thái rời bỏ", 340))
    with col6:
        fig = px.box(dfp, x="Status", y="Balance", color="Status", color_discrete_map=color_map,
                     category_orders={"Status": ["Không rời bỏ", "Rời bỏ"]})
        fig.update_layout(showlegend=False)
        fig.update_xaxes(title="")
        show_plot("card_chart_11", style_fig(fig, "Số dư theo trạng thái rời bỏ", 340))

    col7, col8 = st.columns(2)
    with col7:
        show_plot("card_chart_10", rate_bar(df.assign(IsActiveMember=df["IsActiveMember"].map({0: "Không tích cực", 1: "Tích cực"})),
                           "IsActiveMember", "Tỷ lệ rời bỏ theo mức độ tích cực"))
    with col8:
        num_cols = [c for c in df.select_dtypes(include=[np.number]).columns
                    if c not in ("CustomerId", "RowNumber")]
        corr = df[num_cols].corr()
        fig = px.imshow(corr, text_auto=".2f", zmin=-1, zmax=1, aspect="auto",
                        color_continuous_scale=[[0, ROSE], [0.5, "#FFFFFF"], [1, EMERALD]])
        fig.update_traces(textfont=dict(size=10, color=TEXT))
        fig.update_layout(coloraxis_colorbar=dict(thickness=10, len=0.8))
        show_plot("card_chart_9", style_fig(fig, "Ma trận tương quan", 340))


# ----------------------------------------------------------------------------
# TAB 2
# ----------------------------------------------------------------------------
# Giao diện (đã sửa)
def render_tab_prediction(pipeline, threshold: float):
    st.subheader("Churn Prediction")
    vh = very_high_cutoff(threshold)
    st.markdown(
        f"<div class='risk-card'><div class='lbl'>Ngưỡng phân tầng (optimal threshold = {threshold:.4f})</div>"
        f"{pill(TIER_SAFE)} &nbsp;p &lt; {threshold:.4f} &nbsp;&nbsp; "
        f"{pill(TIER_HIGH)} &nbsp;{threshold:.4f} ≤ p &lt; {vh:.4f} &nbsp;&nbsp; "
        f"{pill(TIER_VERY_HIGH)} &nbsp;p ≥ {vh:.4f}</div>", unsafe_allow_html=True)
    st.write("")

    mode = st.radio("Chế độ dự báo", ["Từng khách hàng (nhập form)", "Hàng loạt (tải file CSV)"],
                    horizontal=True)

    if mode.startswith("Từng"):
        with st.container(key="card_prediction_form"), st.form("single_form", border=False):
            c1, c2, c3 = st.columns(3)
            credit = c1.number_input("CreditScore", 300, 900, 650, 1)
            geo = c1.selectbox("Geography", ["France", "Germany", "Spain"])
            gender = c1.selectbox("Gender", ["Female", "Male"])
            age = c2.number_input("Age", 18, 100, 40, 1)
            tenure = c2.number_input("Tenure (năm)", 0, 10, 5, 1)
            balance = c2.number_input("Balance", 0.0, 1_000_000.0, 76000.0, 1000.0)
            n_prod = c3.number_input("NumOfProducts", 1, 4, 1, 1)
            has_card = c3.selectbox("HasCrCard", [1, 0], format_func=lambda v: "Có" if v else "Không")
            active = c3.selectbox("IsActiveMember", [1, 0], format_func=lambda v: "Có" if v else "Không")
            salary = c3.number_input("EstimatedSalary", 0.0, 1_000_000.0, 100000.0, 1000.0)
            submitted = st.form_submit_button("Dự báo", type="primary")
        if submitted:
            try:
                row = pd.DataFrame([{
                    "CreditScore": credit, "Geography": geo, "Gender": gender, "Age": age,
                    "Tenure": tenure, "Balance": balance, "NumOfProducts": n_prod,
                    "HasCrCard": has_card, "IsActiveMember": active, "EstimatedSalary": salary}])
                p = float(predict_proba_df(pipeline, row)[0])
                tier = str(classify_risk(np.array([p]), threshold, vh)[0])
                m1, m2 = st.columns(2)
                m1.container(key="card_metric_477").metric("Xác suất rời bỏ (predict_proba)", f"{p*100:.2f}%")
                m2.markdown(f"<div class='risk-card'><div class='lbl'>Phân tầng rủi ro</div>{pill(tier)}</div>",
                            unsafe_allow_html=True)
                gauge = go.Figure(go.Indicator(
                    mode="gauge+number", value=p * 100, number=dict(suffix="%", font=dict(color=NAVY)),
                    gauge=dict(axis=dict(range=[0, 100]), bar=dict(color=NAVY, thickness=0.25),
                               steps=[dict(range=[0, threshold * 100], color="rgba(0,113,227,.18)"),
                                      dict(range=[threshold * 100, vh * 100], color="rgba(232,115,12,.22)"),
                                      dict(range=[vh * 100, 100], color="rgba(229,72,77,.25)")],
                               threshold=dict(line=dict(color=NAVY, width=3), value=threshold * 100))))
                show_plot("card_chart_3", style_fig(gauge, "Mức độ rủi ro rời bỏ", 280))
                if tier == TIER_SAFE:
                    st.success("Khách hàng ở mức an toàn, chưa cần can thiệp ưu tiên.")
                else:
                    st.warning("Khách hàng thuộc nhóm nguy cơ - nên đưa vào danh sách chăm sóc (Budget Optimization).")
            except Exception as e:
                st.error(f"Không thể dự báo: {e}")
    else:
        template = pd.DataFrame([{
            "CreditScore": 650, "Geography": "France", "Gender": "Female", "Age": 40, "Tenure": 5,
            "Balance": 76000.0, "NumOfProducts": 1, "HasCrCard": 1, "IsActiveMember": 1,
            "EstimatedSalary": 100000.0}])
        st.download_button("⬇️ Tải file CSV mẫu", template.to_csv(index=False).encode("utf-8-sig"),
                           "mau_du_bao.csv", "text/csv", on_click="ignore")
        st.caption("Các cột bắt buộc: " + ", ".join(FEATURE_COLS) + " (có thể kèm CustomerId).")
        up = st.file_uploader("Tải file CSV khách hàng", type=["csv"])
        if up is not None:
            try:
                data = pd.read_csv(up)
                missing = [c for c in FEATURE_COLS if c not in data.columns]
                if missing:
                    st.error(f"File thiếu các cột: {', '.join(missing)}")
                    return
                if data[FEATURE_COLS].isnull().any().any():
                    n_bad = int(data[FEATURE_COLS].isnull().any(axis=1).sum())
                    st.warning(f"Loại bỏ {n_bad} dòng có giá trị thiếu.")
                    data = data.dropna(subset=FEATURE_COLS).reset_index(drop=True)
                if data.empty:
                    st.error("Không còn dữ liệu hợp lệ để dự báo.")
                    return
                prob = predict_proba_df(pipeline, data)
                out = data.copy()
                out["Churn_Probability"] = prob
                out["Risk_Tier"] = classify_risk(prob, threshold, vh)
                counts = out["Risk_Tier"].value_counts()
                c1, c2, c3, c4 = st.columns(4)
                c1.container(key="card_metric_523").metric("Tổng số KH", f"{len(out):,}")
                c2.container(key="card_metric_524").metric(TIER_VERY_HIGH, int(counts.get(TIER_VERY_HIGH, 0)))
                c3.container(key="card_metric_525").metric(TIER_HIGH, int(counts.get(TIER_HIGH, 0)))
                c4.container(key="card_metric_526").metric(TIER_SAFE, int(counts.get(TIER_SAFE, 0)))
                order = [TIER_VERY_HIGH, TIER_HIGH, TIER_SAFE]
                cl, cr = st.columns([1, 2])
                with cl:
                    fig = go.Figure(go.Pie(
                        labels=order, values=[int(counts.get(t, 0)) for t in order], hole=0.6, sort=False,
                        marker=dict(colors=[TIER_COLORS[t] for t in order], line=dict(color="#fff", width=2)),
                        hovertemplate="<b>%{label}</b><br>%{value:,} KH (%{percent})<extra></extra>"))
                    show_plot("card_chart_2", style_fig(fig, "Phân bố tầng rủi ro", 330))
                with cr:
                    fig = px.histogram(out, x="Churn_Probability", color="Risk_Tier", nbins=30,
                                       color_discrete_map=TIER_COLORS, category_orders={"Risk_Tier": order})
                    fig.update_layout(legend_title_text="")
                    fig.update_yaxes(title="Số khách hàng")
                    show_plot("card_chart_1", style_fig(fig, "Phân phối xác suất rời bỏ", 330))
                show_data_card("card_table_4", out.sort_values("Churn_Probability", ascending=False),
                             use_container_width=True, height=400)
                st.download_button("⬇️ Tải kết quả dự báo (CSV)", out.to_csv(index=False).encode("utf-8-sig"),
                                   "ket_qua_du_bao.csv", "text/csv", on_click="ignore")
            except Exception as e:
                st.error(f"Lỗi xử lý file: {e}")


# ----------------------------------------------------------------------------
# TAB 3
# ----------------------------------------------------------------------------
# Giao diện (đã sửa)
def render_tab_budget(pop: pd.DataFrame):
    st.subheader("Budget Optimization")
    if pop.empty:
        st.warning("Không có khách hàng trong phạm vi đã chọn.")
        return
    budget_m = st.number_input("Ngân sách chăm sóc (triệu VNĐ)", min_value=0.0, value=20.0, step=0.001, format="%.3f")
    budget = budget_m * 1_000_000
    try:
        result = solve_ilp_cached(pop, float(budget))
        z, chosen = result["z"], result["chosen"]
    except Exception as e:
        st.error(f"Lỗi giải ILP: {e}")
        return

    status_label = "Tối ưu được chứng nhận" if result["optimal"] else "Nghiệm khả thi — chưa chứng nhận tối ưu"
    st.info(f"{status_label} | status={result['status']} | MIP gap={result['mip_gap']} | {result['message']}")
    metadata = campaign_metadata(pop, budget, result)
    st.caption("Z: điểm proxy; không phải lợi nhuận hoặc ROI VNĐ. Call ≤100, Voucher ≤200; mỗi KH tối đa một hành động.")

    res = pop[["CustomerId", "Geography", "Gender", "Age", "Balance", "Churn_Probability",
               "Customer_Value_Vi"]].copy()
    res["Phuong_an"] = [ACTION_NAMES[j] if j >= 0 else "None" for j in chosen]
    res["Chi_phi_VND"] = [CAMPAIGN_ACTIONS[a]["Cost"] if a != "None" else 0 for a in res["Phuong_an"]]
    gain = _gain_matrix(pop)
    res["Gia_tri_ky_vong"] = [gain[i, j] if j >= 0 else 0.0 for i, j in enumerate(chosen)]
    res = res.sort_values(["Gia_tri_ky_vong"], ascending=False).reset_index(drop=True)

    spent = int(res["Chi_phi_VND"].sum())
    n_treated = int((res["Phuong_an"] != "None").sum())
    c1, c2, c3, c4 = st.columns(4)
    c1.container(key="card_metric_577").metric("Giá trị kỳ vọng (điểm proxy)", f"{z:,.2f}")
    c2.container(key="card_metric_578").metric("Chi phí thực tế (VNĐ)", fmt_vnd(spent))
    c3.container(key="card_metric_579").metric("Ngân sách sử dụng", f"{spent/budget*100 if budget else 0:.1f}%")
    c4.container(key="card_metric_580").metric("KH được chăm sóc", f"{n_treated:,} / {len(res):,}")
    st.write("")

    labels = ACTION_NAMES + ["None"]
    dist = res["Phuong_an"].value_counts().reindex(labels, fill_value=0)
    cost_by = res.groupby("Phuong_an")["Chi_phi_VND"].sum().reindex(labels, fill_value=0)
    col1, col2 = st.columns(2)
    with col1:
        fig = go.Figure(go.Bar(
            x=dist.index, y=dist.values, marker_color=[ACTION_COLORS[a] for a in dist.index],
            text=dist.values, textposition="outside",
            customdata=cost_by.values,
            hovertemplate="<b>%{x}</b><br>Số KH: %{y:,}<br>Chi phí: %{customdata:,.0f} VNĐ<extra></extra>"))
        fig.update_yaxes(title="Số khách hàng", range=[0, max(dist.max() * 1.2, 1)])
        show_plot("card_chart_8", style_fig(fig, "Số khách hàng theo phương án", 340))
    with col2:
        remain = max(budget - spent, 0)
        names = [a for a in ACTION_NAMES if cost_by[a] > 0] + ["Còn dư"]
        vals = [cost_by[a] for a in ACTION_NAMES if cost_by[a] > 0] + [remain]
        cols = [ACTION_COLORS.get(n, MUTED) for n in names]
        fig = go.Figure(go.Pie(labels=names, values=vals, hole=0.6, sort=False,
                               marker=dict(colors=cols, line=dict(color="#fff", width=2)),
                               hovertemplate="<b>%{label}</b><br>%{value:,.0f} VNĐ (%{percent})<extra></extra>"))
        fig.add_annotation(text=f"<b>{budget_m}</b><br>triệu VNĐ", showarrow=False,
                           font=dict(size=16, color=NAVY))
        show_plot("card_chart_7", style_fig(fig, "Cơ cấu sử dụng ngân sách", 340))

    summary = pd.DataFrame({"Phuong_an": dist.index, "So_KH": dist.values, "Chi_phi_VND": cost_by.values})
    summary.loc[len(summary)] = ["TONG", int(dist.sum()), int(cost_by.sum())]
    show_data_card("card_table_3", summary, use_container_width=True, hide_index=True)
    st.caption(f"Ngân sách: {fmt_vnd(budget)} VNĐ | Còn dư: {fmt_vnd(budget - spent)} VNĐ")

    show_data_card("card_table_2", res, use_container_width=True, height=380)

    summary_x = pd.DataFrame({
        "Chi_tieu": ["Ngan_sach_VND", "Chi_phi_thuc_te_VND", "Z_ky_vong", "So_KH_duoc_cham_soc"],
        "Gia_tri": [budget, spent, z, n_treated]})
    summary_x = pd.concat([summary_x, pd.DataFrame({"Chi_tieu":list(metadata),
        "Gia_tri":[json.dumps(v,ensure_ascii=False) for v in metadata.values()]})],ignore_index=True)
    d1, d2, _ = st.columns([1, 1, 3])
    try:
        d1.download_button("⬇️ Xuất Excel (.xlsx)", to_excel_bytes(res, summary_x),
                           f"phan_bo_ngan_sach_{budget_m}tr.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", on_click="ignore")
    except Exception as e:
        d1.error(f"Không thể tạo file Excel (cần openpyxl): {e}")
    d2.download_button("⬇️ Xuất CSV (.csv)", res.to_csv(index=False).encode("utf-8-sig"),
                       f"phan_bo_ngan_sach_{budget_m}tr.csv", "text/csv", on_click="ignore")
    st.download_button("Tải cấu hình và trạng thái (JSON)", json.dumps(metadata,ensure_ascii=False,indent=2),
                       "phan_bo_metadata.json", "application/json", on_click="ignore")


# ----------------------------------------------------------------------------
# TAB 4
# ----------------------------------------------------------------------------
# Giao diện (đã sửa)
def render_tab_scenarios(pop: pd.DataFrame):
    st.subheader("Scenario Comparison")
    if pop.empty:
        st.warning("Không có khách hàng trong phạm vi đã chọn.")
        return
    budgets = st.multiselect("Các mốc ngân sách (triệu VNĐ)", [0,1,2,5]+list(range(10, 55, 5)),
                             default=[10, 20, 30, 40, 50])
    if not budgets:
        st.info("Hãy chọn ít nhất một mốc ngân sách.")
        return
    if not st.button("Chạy so sánh chiến lược"):
        st.info("Chọn ngân sách rồi bấm Chạy so sánh chiến lược.")
        return
    try:
        df_s = scenario_table(pop, tuple(sorted(budgets)))
    except Exception as e:
        st.error(f"Lỗi mô phỏng kịch bản: {e}")
        return

    x = df_s["Ngân sách (triệu VNĐ)"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=df_s["ILP Optimization"], name="ILP Optimization (DSS)",
                             mode="lines+markers", line=dict(color=EMERALD, width=3.5),
                             marker=dict(size=10, symbol="circle")))
    fig.add_trace(go.Scatter(x=x,y=df_s["Heuristic"],name="Heuristic",mode="lines+markers"))
    fig.add_trace(go.Scatter(x=x, y=df_s["Highest Risk Priority"], name="Highest Risk Priority",
                             mode="lines+markers", line=dict(color=AMBER, width=2.5),
                             marker=dict(size=9, symbol="square")))
    fig.add_trace(go.Scatter(x=x, y=df_s["Random Allocation"], name="Random Allocation (Baseline)",
                             mode="lines+markers", line=dict(color=MUTED, width=2.5, dash="dash"),
                             marker=dict(size=9, symbol="triangle-up")))
    fig.update_xaxes(title="Ngân sách chăm sóc (triệu VNĐ)", tickmode="array", tickvals=list(x))
    fig.update_yaxes(title="Giá trị kỳ vọng Z (điểm proxy)")
    fig.update_layout(hovermode="x unified")
    show_plot("card_chart_17", style_fig(fig, "Điểm mục tiêu mô phỏng theo ngân sách", 440))

    tbl = df_s.copy()
    tbl["ILP vs Highest Risk (%)"] = (tbl["ILP Optimization"] / tbl["Highest Risk Priority"].replace(0, np.nan) - 1) * 100
    tbl["ILP vs Random (%)"] = (tbl["ILP Optimization"] / tbl["Random Allocation"].replace(0, np.nan) - 1) * 100
    show_data_card("card_table_1", tbl.style.format({
        "ILP Optimization": "{:,.2f}", "Highest Risk Priority": "{:,.2f}", "Random Allocation": "{:,.2f}",
        "ILP vs Highest Risk (%)": "{:+.1f}", "ILP vs Random (%)": "{:+.1f}"}),
        use_container_width=True, hide_index=True)
    st.download_button("⬇️ Tải bảng so sánh (CSV)", df_s.to_csv(index=False).encode("utf-8-sig"),
                       "so_sanh_kich_ban.csv", "text/csv", on_click="ignore")
    st.caption("Z tính bằng điểm proxy. Random: trung bình 30 seed 42–71. Highest Risk: ưu tiên P, sau đó gain của hành động khả thi. Các chiến lược chung chi phí và capacity; xem Certified_Optimal trước khi kết luận ILP tối ưu.")
    st.download_button("Tải cấu hình so sánh (JSON)", json.dumps(campaign_metadata(pop,None,None),ensure_ascii=False,indent=2),
                       "scenario_metadata.json","application/json", on_click="ignore")


# ----------------------------------------------------------------------------
# TAB 5
# ----------------------------------------------------------------------------
def shap_beeswarm(values: np.ndarray, X_df: pd.DataFrame) -> go.Figure:
    """Beeswarm tương tác bằng Plotly: màu = giá trị đặc trưng (chuẩn hóa), trục x = SHAP value."""
    imp = np.abs(values).mean(axis=0)
    order = np.argsort(imp)  # ít quan trọng -> nhiều (nhiều nhất nằm trên cùng)
    rng = np.random.default_rng(RANDOM_STATE)
    fig = go.Figure()
    for pos, k in enumerate(order):
        col = X_df.columns[k]
        raw_vals = X_df[col].values
        rng_v = raw_vals.max() - raw_vals.min()
        norm = (raw_vals - raw_vals.min()) / rng_v if rng_v > 0 else np.zeros_like(raw_vals)
        jitter = rng.uniform(-0.3, 0.3, size=len(raw_vals))
        fig.add_trace(go.Scatter(
            x=values[:, k], y=np.full(len(raw_vals), pos) + jitter, mode="markers",
            marker=dict(size=5, color=norm, colorscale=[[0, BLUE], [1, ROSE]], cmin=0, cmax=1, opacity=0.7,
                        showscale=(pos == len(order) - 1),
                        colorbar=dict(title="Giá trị<br>đặc trưng", thickness=10, len=0.6,
                                      tickvals=[0, 1], ticktext=["Thấp", "Cao"])),
            customdata=raw_vals, showlegend=False,
            hovertemplate=f"<b>{col}</b><br>SHAP: %{{x:.3f}}<br>Giá trị (đã chuẩn hóa): %{{customdata:.3f}}<extra></extra>"))
    fig.update_yaxes(tickmode="array", tickvals=list(range(len(order))),
                     ticktext=[X_df.columns[k] for k in order])
    fig.add_vline(x=0, line_color=MUTED, line_width=1)
    fig.update_xaxes(title="SHAP value (tác động lên xác suất lớp 1 của RF cơ sở)")
    return style_fig(fig, "Beeswarm - mức độ & xu hướng đóng góp", 460)


def shap_waterfall(values_row: np.ndarray, data_row: np.ndarray, names: list, base: float,
                   top_n: int = 10) -> go.Figure:
    """Waterfall tương tác bằng Plotly cho một khách hàng."""
    idx = np.argsort(-np.abs(values_row))
    top = idx[:top_n]
    rest = idx[top_n:]
    labels = [f"{names[k]} = {data_row[k]:.2f}" for k in top]
    vals = [float(values_row[k]) for k in top]
    if len(rest) > 0:
        labels.append(f"{len(rest)} đặc trưng khác")
        vals.append(float(values_row[rest].sum()))
    final = base + sum(vals)
    fig = go.Figure(go.Waterfall(
        orientation="h", measure=["absolute"] + ["relative"] * len(vals) + ["total"],
        y=["E[f(x)] (giá trị nền)"] + labels + ["f(x) (đầu ra mô hình)"],
        x=[base] + vals + [final],
        text=[f"{base:.2f}"] + [f"{v:+.3f}" for v in vals] + [f"{final:.2f}"],
        connector=dict(line=dict(color=MUTED, width=1)),
        increasing=dict(marker=dict(color=ROSE)), decreasing=dict(marker=dict(color=EMERALD)),
        totals=dict(marker=dict(color=NAVY))))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="xác suất lớp 1 của RF cơ sở")
    return style_fig(fig, "Waterfall - đóng góp của từng đặc trưng (đỏ: tăng nguy cơ, xanh: giảm)", 460)


# Giao diện (đã sửa)
def render_tab_shap(pipeline):
    st.subheader("Explainable AI (SHAP)")
    st.container(key="shap_notice").markdown(f"**Giới hạn diễn giải SHAP**  \n{DISCLAIMER}")
    st.caption("SHAP giải thích xác suất lớp 1 của RF cơ sở; không trực tiếp giải thích xác suất sau sigmoid. Mẫu thuộc Test; không chứng minh nhân quả.")
    if not SHAP_OK:
        st.error("Chưa cài thư viện shap. Chạy: pip install shap")
        return
    n = st.slider("Số mẫu dùng để tính SHAP", 200, 1500, 200, 100)
    try:
        sample, X_df, values, base = compute_shap(n)
    except Exception as e:
        st.error(f"Không thể tính SHAP: {e}")
        st.code(traceback.format_exc())
        return

    col1, col2 = st.columns(2)
    with col1:
        try:
            show_plot("card_chart_4", shap_beeswarm(values, X_df))
        except Exception as e:
            st.error(f"Lỗi vẽ beeswarm: {e}")
    with col2:
        imp = pd.Series(np.abs(values).mean(axis=0), index=X_df.columns).sort_values()
        fig = go.Figure(go.Bar(
            x=imp.values, y=imp.index, orientation="h",
            marker=dict(color=imp.values, colorscale=[[0, "#CBD5E1"], [1, NAVY]]),
            hovertemplate="<b>%{y}</b><br>mean|SHAP|: %{x:.4f}<extra></extra>"))
        fig.update_xaxes(title="mean(|SHAP value|)")
        show_plot("card_chart_6", style_fig(fig, "Tầm quan trọng trung bình |SHAP|", 460))

    st.write("")
    st.markdown("**Giải thích từng khách hàng (Waterfall)**")
    pos = st.number_input("Chọn khách hàng trong mẫu (thứ tự)", 0, len(X_df) - 1, 0, 1)
    try:
        show_plot("card_chart_5", shap_waterfall(values[pos], X_df.iloc[pos].values, list(X_df.columns), base))
        show_data_card("card_table_0", sample.iloc[[pos]], use_container_width=True, hide_index=True)
    except Exception as e:
        st.error(f"Lỗi vẽ waterfall: {e}")



# ----------------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------------
# Giao diện (đã sửa)
def main():
    # Sidebar và tiêu đề theo template Vigilant Core (đã sửa).
    with st.sidebar:
        st.container(key="sidebar_brand").markdown(
            "<div class='brand'>Vigilant Core</div><div class='tagline'>Retention AI & Decision Support</div>",
            unsafe_allow_html=True)
        # Điều hướng một phân hệ tại mỗi lần chạy (đã sửa).
        with st.container(key="sidebar_navigation"):
            selected_page = st.radio(
                "Phân hệ",
                ["Executive Dashboard", "Churn Prediction", "Budget Optimization",
                 "Scenario Comparison", "Explainable AI (SHAP)"],
                key="active_page",
                label_visibility="collapsed",
            )
    st.container(key="masthead").markdown(
        "<div class='hero'><div class='eyebrow'>Strategic Portfolio Analytics</div><h1>Executive Retention &amp; Decision Intelligence</h1>"
        "<p>Churn Prediction khách hàng &amp; tối ưu hóa ngân sách chăm sóc "
        "· Random Forest sigmoid · ILP (HiGHS) · SHAP</p></div>", unsafe_allow_html=True)
    st.info("Nguyên mẫu DSS phục vụ thực nghiệm; đề xuất dựa trên giả định mô phỏng.")

    # Nạp tài nguyên
    try:
        df = load_data()
    except Exception as e:
        st.error(f"Không đọc được dữ liệu `{DATA_PATH}`: {e}")
        st.stop()
    try:
        pipeline, threshold = load_model_assets()
    except Exception as e:
        st.error(f"Không tải được mô hình/ngưỡng trong `{BASE_DIR / 'models'}`: {e}")
        st.stop()

    with st.sidebar, st.container(key="sidebar_settings"):
        st.markdown("**Phạm vi chiến dịch**")
        st.write(f"Ngưỡng tối ưu: **{threshold:.4f}**")
        scope_label = st.radio(
            "Tập khách hàng tối ưu hóa ngân sách và so sánh chiến lược",
            ["Tập Test độc lập (1.500 KH)", "Toàn bộ dữ liệu (mô phỏng như notebook)"],
            help="Test đúng phép chia 70/15/15; không lọc ngưỡng. Toàn bộ dữ liệu gồm Train/Validation/Test, chỉ dùng mô phỏng phân bổ.")
        st.caption("Chi phí: Email 5.000 | Call 20.000 | Voucher 50.000 VNĐ/KH")
        st.caption("V: điểm proxy; E: Beta mô phỏng 30 seed. Chưa kiểm chứng can thiệp thực địa. Calibration750 và selection750 tách nhau trong Validation.")

    scope = "test" if scope_label.startswith("Tập Test") else "all"
    try:
        pop = build_population(scope)
    except Exception as e:
        st.error(f"Lỗi xây dựng tập khách hàng nguy cơ: {e}")
        st.code(traceback.format_exc())
        pop = pd.DataFrame()
    st.sidebar.container(key="sidebar_population").metric("KH trong phạm vi tối ưu", f"{len(pop):,}")

    # Chỉ dựng giao diện của phân hệ đang chọn (đã sửa).
    if selected_page == "Executive Dashboard":
        render_tab_dashboard(df)
    elif selected_page == "Churn Prediction":
        render_tab_prediction(pipeline, threshold)
    elif selected_page == "Budget Optimization":
        render_tab_budget(pop)
    elif selected_page == "Scenario Comparison":
        render_tab_scenarios(pop)
    else:
        render_tab_shap(pipeline)


# Khung ứng dụng (đã sửa)
with st.container(key="workspace"):
    main()
