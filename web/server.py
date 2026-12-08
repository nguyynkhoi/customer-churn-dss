# -*- coding: utf-8 -*-
"""FastAPI cho Churn DSS. Chạy: .\\.venv\\Scripts\\python.exe -m uvicorn web.server:app --host 127.0.0.1 --port 8000"""
import io
import json
import signal
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from pydantic import BaseModel, Field

from web import core

STATIC_DIR = Path(__file__).resolve().parent / "static"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_SCENARIO_BUDGETS = 12


@asynccontextmanager
async def lifespan(_app):
    core.warm_up()
    yield


app = FastAPI(title="Churn DSS", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
# Chặn DNS rebinding: chỉ nhận Host cục bộ (server chỉ bind 127.0.0.1).
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])


def _bad(e: Exception):
    raise HTTPException(status_code=400, detail=str(e))


def _records(df: pd.DataFrame) -> list:
    # NaN -> null để JSON hợp lệ.
    return json.loads(df.to_json(orient="records", force_ascii=False))


def _download(data: bytes, filename: str, media: str) -> Response:
    return Response(data, media_type=media, headers={"Content-Disposition": f'attachment; filename="{filename}"'})


# ---------------------------------------------------------------- tổng quan
@app.get("/api/overview")
def overview():
    return core.overview()


# ---------------------------------------------------------------- dự báo
class Customer(BaseModel):
    CreditScore: int
    Geography: Literal["France", "Germany", "Spain"]
    Gender: Literal["Female", "Male"]
    Age: int
    Tenure: int
    Balance: float
    NumOfProducts: int
    HasCrCard: int
    IsActiveMember: int
    EstimatedSalary: float


@app.post("/api/predict")
def predict(c: Customer):
    pipeline, threshold = core.load_model_assets()
    vh = core.very_high_cutoff(threshold)
    try:
        p = float(core.predict_proba_df(pipeline, pd.DataFrame([c.model_dump()]))[0])
    except Exception as e:
        _bad(e)
    return {"probability": p, "tier": str(core.classify_risk(np.array([p]), threshold, vh)[0]),
            "threshold": threshold, "very_high_cut": vh}


@app.get("/api/predict/sample.csv")
def sample_csv():
    data = pd.DataFrame([core.SAMPLE_ROW]).to_csv(index=False).encode("utf-8-sig")
    return _download(data, "mau_du_bao.csv", "text/csv")


@app.post("/api/predict/batch")
async def predict_batch(file: UploadFile = File(...)):
    raw = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        _bad(ValueError("File vượt quá 10 MB."))
    try:
        out, warnings = core.predict_batch(pd.read_csv(io.BytesIO(raw)))
    except Exception as e:
        _bad(e)
    _, threshold = core.load_model_assets()
    counts = out["Risk_Tier"].value_counts()
    return {"rows": _records(out), "columns": list(out.columns), "warnings": warnings,
            "counts": {t: int(counts.get(t, 0)) for t in [core.TIER_VERY_HIGH, core.TIER_HIGH, core.TIER_SAFE]},
            "threshold": threshold, "very_high_cut": core.very_high_cutoff(threshold)}


# ---------------------------------------------------------------- tối ưu ngân sách
class OptimizeIn(BaseModel):
    budget: float = Field(core.DEFAULT_BUDGET_VND, ge=0, le=1e12)
    scope: Literal["test", "all"] = "test"


def _allocation(budget: float, scope: str):
    try:
        return core.allocation(scope, float(budget))
    except (ValueError, RuntimeError) as e:
        _bad(e)


@app.post("/api/optimize")
def optimize(body: OptimizeIn):
    a = _allocation(body.budget, body.scope)
    r = a["result"]
    return {
        "budget": body.budget, "scope": body.scope, "population": len(a["table"]),
        "z": r["z"], "spent": a["spent"], "treated": a["n_treated"],
        "solver": {k: r[k] for k in ["status", "message", "optimal", "mip_gap", "seconds"]},
        "actions": [{"action": k, "customers": int(a["dist"][k]), "cost": int(a["cost_by"][k]),
                     "unit_cost": core.CAMPAIGN_ACTIONS.get(k, {}).get("Cost", 0),
                     "capacity": core.ACTION_CAPACITIES.get(k)} for k in a["dist"].index],
        "rows": _records(a["table"]),
    }


@app.get("/api/optimize/export")
def optimize_export(budget: float = core.DEFAULT_BUDGET_VND, scope: Literal["test", "all"] = "test",
                    fmt: Literal["csv", "xlsx", "json"] = "csv"):
    a = _allocation(OptimizeIn(budget=budget, scope=scope).budget, scope)
    name = f"phan_bo_ngan_sach_{budget / 1e6:g}tr_{scope}"
    if fmt == "xlsx":
        return _download(core.to_excel_bytes(a["table"], a["summary_x"]), name + ".xlsx",
                         "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    if fmt == "json":
        return _download(json.dumps(a["metadata"], ensure_ascii=False, indent=2).encode("utf-8"),
                         "phan_bo_metadata.json", "application/json")
    return _download(a["table"].to_csv(index=False).encode("utf-8-sig"), name + ".csv", "text/csv")


# ---------------------------------------------------------------- so sánh kịch bản
class ScenarioIn(BaseModel):
    budgets: list[float] = Field(default_factory=lambda: [10, 20, 30, 40, 50],
                                 min_length=1, max_length=MAX_SCENARIO_BUDGETS)
    scope: Literal["test", "all"] = "test"


def _scenarios(budgets, scope):
    if any(not np.isfinite(b) or b < 0 or b > 1000 for b in budgets):
        _bad(ValueError("Mỗi mốc ngân sách phải trong [0, 1000] triệu VNĐ."))
    try:
        # Mốc nguyên giữ kiểu int như app.py để CSV ghi "10" thay vì "10.0".
        return core.scenario_table(scope, tuple(sorted({int(b) if float(b).is_integer() else b for b in budgets})))
    except (ValueError, RuntimeError) as e:
        _bad(e)


@app.post("/api/scenarios")
def scenarios(body: ScenarioIn):
    df = _scenarios(body.budgets, body.scope)
    return {"scope": body.scope, "rows": _records(df)}


@app.get("/api/scenarios/export")
def scenarios_export(budgets: str = "10,20,30,40,50", scope: Literal["test", "all"] = "test"):
    try:
        values = [float(b) for b in budgets.split(",") if b.strip()]
    except ValueError as e:
        _bad(e)
    df = _scenarios(ScenarioIn(budgets=values, scope=scope).budgets, scope)
    return _download(df.to_csv(index=False).encode("utf-8-sig"), "so_sanh_kich_ban.csv", "text/csv")


# ---------------------------------------------------------------- SHAP
@app.get("/api/shap")
def shap(pos: int = 0):
    try:
        return {**core.shap_global(), "customer": core.shap_customer(pos), "disclaimer": core.DISCLAIMER}
    except ValueError as e:
        _bad(e)


# ---------------------------------------------------------------- vòng đời (dùng bởi launch.pyw)
APP_ID = "churn-dss"
LAST_PING = {"t": time.monotonic()}
SHUTDOWN_HOOK = {"fn": None}  # launch.pyw gán hàm dừng uvicorn; chạy tay thì dùng SIGINT


@app.get("/api/ping")
def ping():
    LAST_PING["t"] = time.monotonic()
    return {"app": APP_ID, "ok": True}


@app.post("/api/shutdown")
def shutdown(request: Request):
    # Chỉ máy cục bộ; header tùy biến buộc preflight CORS nên trang web lạ không gọi được.
    if request.client is None or request.client.host != "127.0.0.1" or request.headers.get("x-churn-dss") != "1":
        raise HTTPException(status_code=403, detail="Chỉ tắt được từ giao diện trên máy này.")
    fn = SHUTDOWN_HOOK["fn"]
    if fn:
        fn()
    else:
        signal.raise_signal(signal.SIGINT)
    return {"ok": True}


@app.exception_handler(Exception)
async def unhandled(_req, exc):
    return JSONResponse(status_code=500, content={"detail": f"Lỗi máy chủ: {exc}"})


app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
