import io
import json
import os
import uuid

import gradio as gr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from openai import OpenAI
from PIL import Image
from scipy.optimize import curve_fit
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

client = OpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key=os.environ.get("GROQ_API_KEY", ""),
)

MODEL_NAME = "openai/gpt-oss-20b"

AUTO_MPG_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/auto-mpg/auto-mpg.data"
)
COLUMN_NAMES = [
    "mpg",
    "cylinders",
    "displacement",
    "horsepower",
    "weight",
    "acceleration",
    "model_year",
    "origin",
    "car_name",
]


def _nonlinear_curve(x, a, b, c):
    return a * np.exp(b * x) + c


def _fit_auto_mpg_models():
    df = pd.read_csv(
        AUTO_MPG_URL,
        sep=r"\s+",
        header=None,
        names=COLUMN_NAMES,
        usecols=range(8),
    )
    X = df[["weight"]]
    y = df["mpg"]

    # 1. 선형회귀
    linear_model = LinearRegression()
    linear_model.fit(X, y)
    y_pred_linear = linear_model.predict(X)

    linear_slope = float(linear_model.coef_[0])
    linear_intercept = float(linear_model.intercept_)
    linear_r2 = float(r2_score(y, y_pred_linear))
    linear_rmse = float(np.sqrt(mean_squared_error(y, y_pred_linear)))
    linear_mae = float(mean_absolute_error(y, y_pred_linear))

    # 2. 비선형회귀
    params, _ = curve_fit(
        _nonlinear_curve,
        df["weight"],
        df["mpg"],
        p0=[100, -0.0005, 10],
        maxfev=10000,
    )
    a, b, c = [float(v) for v in params]
    y_pred_nonlinear = _nonlinear_curve(df["weight"], a, b, c)

    nonlinear_r2 = float(r2_score(y, y_pred_nonlinear))
    nonlinear_rmse = float(np.sqrt(mean_squared_error(y, y_pred_nonlinear)))
    nonlinear_mae = float(mean_absolute_error(y, y_pred_nonlinear))

    return df, {
        "rows": int(len(df)),
        "weight_min": float(df["weight"].min()),
        "weight_max": float(df["weight"].max()),
        "mpg_min": float(df["mpg"].min()),
        "mpg_max": float(df["mpg"].max()),
        "linear": {
            "slope": linear_slope,
            "intercept": linear_intercept,
            "formula": f"MPG = {linear_slope:.6f} * Weight + {linear_intercept:.6f}",
            "r2": round(linear_r2, 4),
            "rmse": round(linear_rmse, 4),
            "mae": round(linear_mae, 4),
        },
        "nonlinear": {
            "a": a,
            "b": b,
            "c": c,
            "formula": f"MPG = {a:.6f} * exp({b:.8f} * Weight) + {c:.6f}",
            "r2": round(nonlinear_r2, 4),
            "rmse": round(nonlinear_rmse, 4),
            "mae": round(nonlinear_mae, 4),
        },
    }


def _create_nonlinear_plot(
    df: pd.DataFrame,
    summary: dict,
    target_weight: float | None = None,
    pred_nonlin: float | None = None,
) -> Image.Image:
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=110)

    ax.scatter(
        df["weight"],
        df["mpg"],
        alpha=0.35,
        s=18,
        color="#64748b",
        label="Actual Data (UCI Auto MPG)",
    )

    x_grid = np.linspace(df["weight"].min(), df["weight"].max(), 200)
    lin = summary["linear"]
    nonlin = summary["nonlinear"]

    y_grid_lin = lin["slope"] * x_grid + lin["intercept"]
    y_grid_nonlin = nonlin["a"] * np.exp(nonlin["b"] * x_grid) + nonlin["c"]

    ax.plot(
        x_grid,
        y_grid_lin,
        linestyle="--",
        linewidth=1.8,
        color="#0284c7",
        label=f"Linear (R²={lin['r2']})",
    )
    ax.plot(
        x_grid,
        y_grid_nonlin,
        linewidth=2.4,
        color="#dc2626",
        label=f"Nonlinear Exp (R²={nonlin['r2']})",
    )

    if target_weight is not None and pred_nonlin is not None:
        ax.scatter(
            [target_weight],
            [pred_nonlin],
            color="#16a34a",
            edgecolor="black",
            s=75,
            zorder=5,
            label=f"Pred @ {target_weight:g}: {pred_nonlin:.2f} MPG",
        )

    ax.set_title("Auto MPG: Nonlinear vs Linear Regression (Weight vs MPG)")
    ax.set_xlabel("Weight")
    ax.set_ylabel("MPG")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="best", fontsize=8.5)
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).copy()


def analyze_auto_mpg(target_weight: float | None = None) -> tuple[str, Image.Image | None]:
    """UCI Auto MPG 데이터셋으로 선형회귀 및 비선형회귀를 수행하고, 선택적으로 특정 Weight의 MPG를 예측하며 그래프를 생성합니다."""
    try:
        df, summary = _fit_auto_mpg_models()
        pred_nonlin_val = None

        if target_weight is not None:
            w = float(target_weight)
            lin = summary["linear"]
            nonlin = summary["nonlinear"]
            pred_lin = lin["slope"] * w + lin["intercept"]
            pred_nonlin = nonlin["a"] * np.exp(nonlin["b"] * w) + nonlin["c"]
            pred_nonlin_val = float(pred_nonlin)
            summary["prediction"] = {
                "weight": w,
                "linear_predicted_mpg": round(float(pred_lin), 4),
                "nonlinear_predicted_mpg": round(pred_nonlin_val, 4),
            }

        plot_img = _create_nonlinear_plot(
            df=df,
            summary=summary,
            target_weight=float(target_weight) if target_weight is not None else None,
            pred_nonlin=pred_nonlin_val,
        )
        return json.dumps(summary, ensure_ascii=False), plot_img
    except Exception as e:
        return json.dumps({"error": str(e)}, ensure_ascii=False), None


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "analyze_auto_mpg",
            "description": (
                "UCI Auto MPG 데이터셋(Weight -> MPG)으로 선형회귀와 비선형회귀 모델의 "
                "회귀식, R², RMSE, MAE 성능 비교를 수행하고, target_weight가 주어지면 해당 무게의 예상 MPG를 계산하며 "
                "비선형회귀 그래프를 함께 생성합니다."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "target_weight": {
                        "type": "number",
                        "description": "연비(MPG)를 예측할 차량 무게(Weight). 특정 무게 예측이 필요 없으면 생략 가능.",
                    }
                },
                "required": [],
            },
        },
    }
]

FUNCTIONS = {
    "analyze_auto_mpg": analyze_auto_mpg,
}

SYSTEM_PROMPT = (
    "당신은 'LLM 기반 자동 데이터분석 시스템'의 분석 비서입니다. "
    "사용자가 이전 대화에서 말한 내용을 정확히 기억하고, Auto MPG 선형회귀/비선형회귀 분석이나 "
    "특정 Weight에 대한 연비 예측, 그래프 요청이 오면 analyze_auto_mpg 도구를 호출해 실행한 뒤 "
    "결과를 명확하고 이해하기 쉽게 설명해 주세요. 그래프는 화면 하단 차트 영역에 함께 표시됩니다."
)

chat_store: dict[str, dict] = {}


def create_new_chat() -> tuple[str, dict]:
    chat_id = str(uuid.uuid4())[:8]
    chat_store[chat_id] = {
        "title": "새 데이터 분석",
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}],
        "ui_history": [],
        "latest_plot": None,
    }
    return chat_id, chat_store[chat_id]


def get_sidebar_choices() -> list[tuple[str, str]]:
    items = list(chat_store.items())[::-1]
    return [(data["title"], cid) for cid, data in items]


def get_or_create_chat(chat_id: str | None) -> tuple[str, dict]:
    if chat_id and chat_id in chat_store:
        return chat_id, chat_store[chat_id]
    if chat_store:
        latest_cid = next(reversed(chat_store))
        return latest_cid, chat_store[latest_cid]
    return create_new_chat()


def run_llm_turn(chat_data: dict, user_message: str) -> tuple[str, Image.Image | None]:
    if not os.environ.get("GROQ_API_KEY"):
        return "GROQ_API_KEY 환경변수가 설정되지 않았습니다.", chat_data.get("latest_plot")

    messages = chat_data["messages"]
    messages.append({"role": "user", "content": user_message})
    latest_plot = chat_data.get("latest_plot")

    while True:
        res = client.chat.completions.
