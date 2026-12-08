# -*- coding: utf-8 -*-
"""Logic thuần của DSS, port từ app.py (nguồn chuẩn) để dùng ngoài Streamlit.

Không import app.py vì app.py gọi st.set_page_config ngay khi import. Các hàm dưới đây
giữ nguyên công thức/thứ tự tính của app.py để kết quả khớp số học.
"""
import hashlib
import io
import json
import time
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "Churn_Modelling.csv"
MODEL_PATH = BASE_DIR / "models" / "rf_sigmoid_teacher_v1.joblib"
THRESHOLD_PATH = BASE_DIR / "models" / "rf_threshold_teacher_v1.joblib"
DEPLOYMENT_PATH = BASE_DIR / "models" / "deployment_rf_v1.json"
TEST_METRICS_PATH = BASE_DIR / "results" / "sensitivity" / "supplementary" / "test_metrics.csv"
RF_SHAP_PATH = BASE_DIR / "results" / "shap" / "rf_shap.npz"

FEATURE_COLS = ["CreditScore", "Geography", "Gender", "Age", "Tenure", "Balance",
                "NumOfProducts", "HasCrCard", "IsActiveMember", "EstimatedSalary"]
CAMPAIGN_ACTIONS = {
    "Email": {"Cost": 5000, "E_mean": 0.15},
    "Call": {"Cost": 20000, "E_mean": 0.35},
    "Voucher": {"Cost": 50000, "E_mean": 0.65},
}
ACTION_NAMES = list(CAMPAIGN_ACTIONS.keys())
RANDOM_STATE = 42
SIMULATION_SEEDS = tuple(range(42, 72))
ACTION_CAPACITIES = {"Call": 100, "Voucher": 200}
DEFAULT_BUDGET_VND = 20_000_000
TIER_VERY_HIGH, TIER_HIGH, TIER_SAFE = "Rất cao", "Cao", "An toàn"
SAMPLE_ROW = {"CreditScore": 650, "Geography": "France", "Gender": "Female", "Age": 40, "Tenure": 5,
              "Balance": 76000.0, "NumOfProducts": 1, "HasCrCard": 1, "IsActiveMember": 1,
              "EstimatedSalary": 100000.0}
DISCLAIMER = ("SHAP chỉ giải thích mức độ đóng góp của các đặc trưng vào kết quả tính toán của mô hình "
              "học máy, không phản ánh nguyên nhân nhân quả thực tế ngoài đời và không bảo chứng một "
              "giải pháp can thiệp chắc chắn mang lại thành công.")


# ---------------------------------------------------------------- tài nguyên
def get_tree_and_prep(pipeline):
    if hasattr(pipeline, "calibrated_classifiers_"):
        pipeline = pipeline.calibrated_classifiers_[0].estimator
    if not hasattr(pipeline, "named_steps") and hasattr(pipeline, "estimator"):
        pipeline = pipeline.estimator
    return pipeline.named_steps["preprocessor"], pipeline.named_steps["classifier"]


@lru_cache(maxsize=1)
def load_model_assets():
    """Nạp RF sigmoid + ngưỡng, kiểm sha256/schema theo deployment_rf_v1.json như app.py."""
    deployment = json.loads(DEPLOYMENT_PATH.read_text(encoding="utf-8"))
    for path, key in [(MODEL_PATH, "model_sha256"), (THRESHOLD_PATH, "threshold_sha256")]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != deployment[key]:
            raise ValueError("Artifact/ngưỡng không khớp deployment RF đã khóa.")
    pipeline = joblib.load(MODEL_PATH)
    threshold = float(np.asarray(joblib.load(THRESHOLD_PATH)).reshape(-1)[0])
    if getattr(pipeline, "method", None) != "sigmoid" or not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Cần mô hình sigmoid và ngưỡng hợp lệ cùng phiên bản; không dùng core thay thế.")
    _, tree = get_tree_and_prep(pipeline)
    if tree.__class__.__name__ != "RandomForestClassifier" or not np.array_equal(pipeline.classes_, [0, 1]):
        raise ValueError("Deployment cần RandomForest lớp [0,1].")
    if list(pipeline.feature_names_in_) != FEATURE_COLS or threshold != deployment["threshold"]:
        raise ValueError("Schema/ngưỡng khác decision lock.")
    return pipeline, threshold


@lru_cache(maxsize=1)
def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


# ---------------------------------------------------------------- dự báo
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


def predict_proba_df(pipeline, df_features: pd.DataFrame) -> np.ndarray:
    validate_prediction_input(df_features)
    probability = pipeline.predict_proba(df_features[FEATURE_COLS])[:, 1]
    if not np.isfinite(probability).all() or ((probability < 0) | (probability > 1)).any():
        raise ValueError("Xác suất dự báo không hợp lệ.")
    return probability


def very_high_cutoff(threshold: float) -> float:
    return threshold + (1.0 - threshold) / 2.0


def classify_risk(prob, threshold: float, very_high_cut: float) -> np.ndarray:
    prob = np.asarray(prob)
    return np.where(prob >= very_high_cut, TIER_VERY_HIGH,
                    np.where(prob >= threshold, TIER_HIGH, TIER_SAFE))


def predict_batch(data: pd.DataFrame):
    """Giống nhánh CSV của app.py: thiếu cột -> lỗi; dòng thiếu giá trị -> cảnh báo và loại."""
    pipeline, threshold = load_model_assets()
    warnings = []
    missing = [c for c in FEATURE_COLS if c not in data.columns]
    if missing:
        raise ValueError(f"File thiếu các cột: {', '.join(missing)}")
    if data[FEATURE_COLS].isnull().any().any():
        n_bad = int(data[FEATURE_COLS].isnull().any(axis=1).sum())
        warnings.append(f"Loại bỏ {n_bad} dòng có giá trị thiếu.")
        data = data.dropna(subset=FEATURE_COLS).reset_index(drop=True)
    if data.empty:
        raise ValueError("Không còn dữ liệu hợp lệ để dự báo.")
    prob = predict_proba_df(pipeline, data)
    out = data.copy()
    out["Churn_Probability"] = prob
    out["Risk_Tier"] = classify_risk(prob, threshold, very_high_cutoff(threshold))
    return out.sort_values("Churn_Probability", ascending=False), warnings


# ---------------------------------------------------------------- population (V, E)
@lru_cache(maxsize=1)
def canonical_split():
    raw = load_data()
    train, holdout = train_test_split(raw.index, test_size=.3, stratify=raw.Exited, random_state=42)
    val, test = train_test_split(holdout, test_size=.5, stratify=raw.loc[holdout, "Exited"], random_state=42)
    return train, val, test


@lru_cache(maxsize=1)
def canonical_population() -> pd.DataFrame:
    raw = load_data()
    pipeline, _ = load_model_assets()
    pop = raw[FEATURE_COLS].copy()
    pop["Churn_Probability"] = predict_proba_df(pipeline, pop)
    pop["CustomerId"] = raw.CustomerId
    train, _, _ = canonical_split()
    cols = ["Balance", "NumOfProducts", "IsActiveMember", "Tenure"]
    minimum = raw.loc[train, cols].min()
    span = raw.loc[train, cols].max() - minimum
    u = ((raw[cols] - minimum) / span.replace(0, 1)).clip(0, 1)
    u.loc[:, span == 0] = 0
    pop["Customer_Value_Vi"] = 100 * (u.to_numpy() @ np.array([.5, .2, .2, .1]))
    alpha = np.array([CAMPAIGN_ACTIONS[a]["E_mean"] * 10 for a in ACTION_NAMES])
    samples = np.stack([np.random.default_rng(seed).beta(alpha, 10-alpha, size=(len(raw), 3))
                        for seed in SIMULATION_SEEDS])
    for j, action in enumerate(ACTION_NAMES):
        pop[f"E_{action}"] = samples.mean(axis=0)[:, j]
    return pop


@lru_cache(maxsize=2)
def build_population(scope: str) -> pd.DataFrame:
    if scope not in {"test", "all"}:
        raise ValueError("Phạm vi phải là test hoặc all.")
    return canonical_population().loc[canonical_split()[2] if scope == "test" else slice(None)].copy()


# ---------------------------------------------------------------- tối ưu ILP + baseline
def _gain_matrix(df_data: pd.DataFrame) -> np.ndarray:
    base = (df_data["Churn_Probability"].values * df_data["Customer_Value_Vi"].values)[:, None]
    E = np.column_stack([df_data[f"E_{a}"].values for a in ACTION_NAMES])
    return base * E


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
    if (not all(np.isfinite(a).all() for a in [p, v, e]) or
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
        return dict(z=0., chosen=np.array([], dtype=int), status=0, message="Empty population", optimal=True,
                    mip_gap=0., cost=0, counts=[0]*m, seconds=0.)
    A = sparse.vstack([
        sparse.csr_matrix(np.tile(costs, n).reshape(1, -1)),
        sparse.kron(sparse.eye(n, format="csr"), np.ones((1, m)), format="csr"),
        sparse.kron(np.ones((1, n)), sparse.eye(m, format="csr"), format="csr")], format="csr")
    upper = np.r_[budget, np.ones(n), limits]
    start = time.perf_counter()
    res = milp(c=-gain.ravel(), integrality=np.ones(n*m), bounds=Bounds(0, 1),
               constraints=LinearConstraint(A, np.zeros(n+1+m), upper),
               options={"time_limit": 120, "presolve": True, "mip_rel_gap": 0.0})
    if res.x is None or res.status not in (0, 1):
        raise RuntimeError(f"Solver status={res.status}: {res.message}; không có kế hoạch được chấp nhận.")
    z, chosen, spent, counts = validate_allocation(res.x, gain, costs, limits, budget)
    if res.fun is None or not np.isclose(z, -res.fun, rtol=1e-7, atol=1e-8):
        raise RuntimeError("Giá trị mục tiêu solver không khớp nghiệm kiểm tra độc lập.")
    optimal = bool(res.status == 0 and res.success)
    gap = getattr(res, "mip_gap", None)
    return dict(z=z, chosen=chosen, status=int(res.status), message=str(res.message), optimal=optimal,
                mip_gap=float(gap) if gap is not None and np.isfinite(gap) else None,
                cost=spent, counts=counts.tolist(), seconds=time.perf_counter()-start)


@lru_cache(maxsize=32)
def solve_cached(scope: str, budget_val: float):
    return solve_ilp_details(build_population(scope), budget_val)


def allocate_baseline(df_data, budget_val, strategy, seed=42):
    budget, costs, limits, gain = optimization_inputs(df_data, budget_val)
    n, m = gain.shape
    if strategy == "Heuristic":
        order = np.argsort(-(gain/costs).ravel(), kind="stable")
    elif strategy == "Highest Risk":
        order = np.array([i*m+j for i in np.argsort(-df_data.Churn_Probability.to_numpy(), kind="stable")
                          for j in np.argsort(-gain[i], kind="stable")], dtype=int)
    elif strategy == "Random":
        order = np.random.default_rng(seed).permutation(n*m)
    else:
        raise ValueError("Chiến lược không hợp lệ.")
    chosen = np.full(n, -1, dtype=int)
    counts = np.zeros(m, dtype=int)
    spent = 0
    for k in order:
        i, j = divmod(int(k), m)
        if chosen[i] < 0 and gain[i, j] > 0 and counts[j] < limits[j] and spent+costs[j] <= budget:
            chosen[i] = j; counts[j] += 1; spent += int(costs[j])
    x = np.zeros((n, m))
    valid = np.flatnonzero(chosen >= 0)
    x[valid, chosen[valid]] = 1
    if n:
        z, chosen, _, _ = validate_allocation(x, gain, costs, limits, budget)
    else:
        z = 0.
    return z, chosen


def simulate_random_allocation(df_data, budget_val, n_runs: int = 30) -> float:
    if n_runs != len(SIMULATION_SEEDS):
        raise ValueError("Đối chiếu chuẩn cần đủ 30 seed 42–71.")
    return float(np.mean([allocate_baseline(df_data, budget_val, "Random", s)[0] for s in SIMULATION_SEEDS]))


@lru_cache(maxsize=64)
def scenario_row(scope: str, b: float) -> dict:
    """Một mốc ngân sách (triệu VNĐ) của scenario_table trong app.py; cache theo từng mốc."""
    df_data = build_population(scope)
    bv = b * 1_000_000
    result = solve_cached(scope, float(bv))
    return {
        "Ngân sách (triệu VNĐ)": b,
        "ILP Optimization": result["z"],
        "Heuristic": allocate_baseline(df_data, bv, "Heuristic")[0],
        "Highest Risk Priority": allocate_baseline(df_data, bv, "Highest Risk")[0],
        "Random Allocation": simulate_random_allocation(df_data, bv),
        "Solver_Status": result["status"], "Certified_Optimal": result["optimal"],
        "MIP_Gap": result["mip_gap"], "Solver_Message": result["message"],
    }


def scenario_table(scope: str, budgets_million) -> pd.DataFrame:
    return pd.DataFrame([scenario_row(scope, b) for b in sorted(budgets_million)])


# ---------------------------------------------------------------- kết quả phân bổ + xuất file
def campaign_metadata(pop, budget, result):
    _, threshold = load_model_assets()
    return {
        "scope": "all_simulation" if set(pop.index) == set(load_data().index) else "test_independent",
        "customer_count": len(pop), "budget_VND": budget, "objective_unit": "proxy_points",
        "model": MODEL_PATH.name, "model_sha256": hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest(),
        "threshold": threshold, "threshold_sha256": hashlib.sha256(THRESHOLD_PATH.read_bytes()).hexdigest(),
        "engine_version": "rf_sigmoid_teacher_v1", "SHAP_unit": "RF base class1 probability",
        "calibration": "sigmoid; calibration750 separate from selection750 (Validation)",
        "V": "100*(.50*Balance+.20*NumOfProducts+.20*IsActiveMember+.10*Tenure); Train MinMax clip[0,1]",
        "E": "Beta(10*mu,10*(1-mu)), mu=[.15,.35,.65]; mean over seeds; full data row order",
        "seeds": list(SIMULATION_SEEDS), "costs_VND": {a: CAMPAIGN_ACTIONS[a]['Cost'] for a in ACTION_NAMES},
        "capacities": {a: ACTION_CAPACITIES.get(a, len(pop)) for a in ACTION_NAMES},
        "solver": {k: v for k, v in result.items() if k != 'chosen'} if result is not None else None,
        "limitations": "V/E/cost assumptions not field-validated; churn probability is not treatment response; no monetary ROI",
    }


def allocation(scope: str, budget: float):
    """Bảng phân bổ + tổng hợp giống render_tab_budget của app.py."""
    pop = build_population(scope)
    result = solve_cached(scope, float(budget))
    chosen = result["chosen"]
    res = pop[["CustomerId", "Geography", "Gender", "Age", "Balance", "Churn_Probability",
               "Customer_Value_Vi"]].copy()
    res["Phuong_an"] = [ACTION_NAMES[j] if j >= 0 else "None" for j in chosen]
    res["Chi_phi_VND"] = [CAMPAIGN_ACTIONS[a]["Cost"] if a != "None" else 0 for a in res["Phuong_an"]]
    gain = _gain_matrix(pop)
    res["Gia_tri_ky_vong"] = [gain[i, j] if j >= 0 else 0.0 for i, j in enumerate(chosen)]
    res = res.sort_values(["Gia_tri_ky_vong"], ascending=False).reset_index(drop=True)
    spent = int(res["Chi_phi_VND"].sum())
    n_treated = int((res["Phuong_an"] != "None").sum())
    labels = ACTION_NAMES + ["None"]
    dist = res["Phuong_an"].value_counts().reindex(labels, fill_value=0)
    cost_by = res.groupby("Phuong_an")["Chi_phi_VND"].sum().reindex(labels, fill_value=0)
    metadata = campaign_metadata(pop, budget, result)
    summary_x = pd.DataFrame({
        "Chi_tieu": ["Ngan_sach_VND", "Chi_phi_thuc_te_VND", "Z_ky_vong", "So_KH_duoc_cham_soc"],
        "Gia_tri": [budget, spent, result["z"], n_treated]})
    summary_x = pd.concat([summary_x, pd.DataFrame({"Chi_tieu": list(metadata),
        "Gia_tri": [json.dumps(v, ensure_ascii=False) for v in metadata.values()]})], ignore_index=True)
    return dict(result=result, table=res, spent=spent, n_treated=n_treated, dist=dist, cost_by=cost_by,
                metadata=metadata, summary_x=summary_x)


def to_excel_bytes(df: pd.DataFrame, summary: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Phan_bo_ngan_sach", index=False)
        summary.to_excel(writer, sheet_name="Tong_hop", index=False)
    return buf.getvalue()


# ---------------------------------------------------------------- tổng quan
@lru_cache(maxsize=1)
def model_metrics() -> dict:
    m = pd.read_csv(TEST_METRICS_PATH).set_index("variant").loc["RF_Sigmoid"]
    return {k: float(m[k]) for k in ["roc_auc", "average_precision", "brier", "F1"]}


def _rate(df, col, labels=None):
    g = df.groupby(col, observed=True)["Exited"].agg(["mean", "count", "sum"])
    return [{"label": str(labels.get(k, k) if labels else k), "rate": float(r["mean"]),
             "count": int(r["count"]), "churned": int(r["sum"])} for k, r in g.iterrows()]


def overview() -> dict:
    df = load_data()
    _, threshold = load_model_assets()
    age_band = pd.cut(df["Age"], [0, 29, 39, 49, 59, 200], labels=["18–29", "30–39", "40–49", "50–59", "60+"])
    return {
        "kpi": {"customers": len(df), "churned": int(df.Exited.sum()), "churn_rate": float(df.Exited.mean()),
                **model_metrics(), "default_budget_vnd": DEFAULT_BUDGET_VND,
                "threshold": threshold, "very_high_cut": very_high_cutoff(threshold),
                "test_size": len(canonical_split()[2])},
        "by": {
            "Geography": _rate(df, "Geography"),
            "Gender": _rate(df, "Gender"),
            "AgeBand": _rate(df.assign(AgeBand=age_band), "AgeBand"),
            "NumOfProducts": _rate(df, "NumOfProducts"),
            "IsActiveMember": _rate(df, "IsActiveMember", {0: "Không tích cực", 1: "Tích cực"}),
        },
    }


# ---------------------------------------------------------------- SHAP
@lru_cache(maxsize=1)
def shap_data():
    """SHAP RF cơ sở (lớp 1) cho 200 KH Test, đã tính sẵn bởi notebook giống compute_shap(200) của app.py."""
    d = np.load(RF_SHAP_PATH, allow_pickle=False)
    return {k: d[k] for k in d.files}


def shap_global() -> dict:
    d = shap_data()
    imp = np.abs(d["values"]).mean(axis=0)
    order = np.argsort(-imp)
    return {"base": float(d["base"]), "n": int(d["values"].shape[0]),
            "importance": [{"feature": str(d["feature_names"][k]), "mean_abs": float(imp[k])} for k in order]}


def shap_customer(pos: int, top_n: int = 10) -> dict:
    d = shap_data()
    values, feats, names = d["values"], d["features"], [str(n) for n in d["feature_names"]]
    if not 0 <= pos < len(values):
        raise ValueError(f"Vị trí phải trong [0, {len(values) - 1}].")
    row = values[pos]
    idx = np.argsort(-np.abs(row))
    steps = [{"label": f"{names[k]} = {feats[pos, k]:.2f}", "value": float(row[k])} for k in idx[:top_n]]
    rest = idx[top_n:]
    if len(rest):
        steps.append({"label": f"{len(rest)} đặc trưng khác", "value": float(row[rest].sum())})
    base = float(d["base"])
    raw = load_data().loc[int(d["OriginalIndex"][pos]), ["CustomerId"] + FEATURE_COLS + ["Exited"]]
    return {"pos": pos, "base": base, "output": base + float(row.sum()), "steps": steps,
            "customer": {k: (v.item() if hasattr(v, "item") else v) for k, v in raw.items()}}


def warm_up():
    """Nạp trước model/dữ liệu/population để request đầu không chậm."""
    load_model_assets(); load_data(); build_population("test"); build_population("all"); shap_data()


if __name__ == "__main__":
    # Tự kiểm: số W0/B20 theo README.
    warm_up()
    for scope, spend, n, z in [("all", 20_000_000, 1900, 15746.15), ("test", 17_980_000, 1496, 4809.40)]:
        a = allocation(scope, float(DEFAULT_BUDGET_VND))
        assert a["n_treated"] == n and abs(a["result"]["z"] - z) < 0.01, (scope, a["n_treated"], a["result"]["z"])
        assert abs(a["spent"] - spend) < 10_000, (scope, a["spent"])
        print(scope, a["spent"], a["n_treated"], round(a["result"]["z"], 4), a["result"]["optimal"])
