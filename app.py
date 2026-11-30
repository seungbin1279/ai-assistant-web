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
        res = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
        )
        msg = res.choices[0].message

        if not msg.tool_calls:
            reply = msg.content or ""
            messages.append({"role": "assistant", "content": reply})
            chat_data["latest_plot"] = latest_plot
            return reply, latest_plot

        messages.append(
            {
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in msg.tool_calls
                ],
            }
        )

        for tc in msg.tool_calls:
            fn = FUNCTIONS.get(tc.function.name)
            try:
                args = json.loads(tc.function.arguments or "{}")
                if fn and tc.function.name == "analyze_auto_mpg":
                    result, plot_img = fn(**args)
                    if plot_img is not None:
                        latest_plot = plot_img
                elif fn:
                    result = fn(**args)
                else:
                    result = json.dumps({"error": "등록되지 않은 도구입니다."}, ensure_ascii=False)
            except Exception as e:
                result = json.dumps({"error": str(e)}, ensure_ascii=False)

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result,
                }
            )


def send_message(user_message: str, current_chat_id: str | None):
    cid, data = get_or_create_chat(current_chat_id)

    if not user_message or not user_message.strip():
        return (
            "",
            list(data["ui_history"]),
            cid,
            gr.update(choices=get_sidebar_choices(), value=cid),
            data.get("latest_plot"),
        )

    clean_msg = user_message.strip()

    if data["title"] == "새 데이터 분석":
        short_title = clean_msg.replace("\n", " ")
        data["title"] = short_title[:18] + ("..." if len(short_title) > 18 else "")

    reply, plot_img = run_llm_turn(data, clean_msg)

    data["ui_history"].append({"role": "user", "content": clean_msg})
    data["ui_history"].append({"role": "assistant", "content": reply})

    return (
        "",
        list(data["ui_history"]),
        cid,
        gr.update(choices=get_sidebar_choices(), value=cid),
        plot_img,
    )


def start_new_chat():
    cid, data = create_new_chat()
    return (
        list(data["ui_history"]),
        cid,
        gr.update(choices=get_sidebar_choices(), value=cid),
        None,
    )


def select_chat(selected_id: str | None, current_chat_id: str | None):
    if not selected_id or selected_id not in chat_store:
        cid, data = get_or_create_chat(current_chat_id)
        return list(data["ui_history"]), cid, data.get("latest_plot")
    data = chat_store[selected_id]
    return list(data["ui_history"]), selected_id, data.get("latest_plot")


def delete_current_chat(current_chat_id: str | None):
    if current_chat_id and current_chat_id in chat_store:
        del chat_store[current_chat_id]

    if chat_store:
        next_cid = next(reversed(chat_store))
        next_data = chat_store[next_cid]
    else:
        next_cid, next_data = create_new_chat()

    return (
        list(next_data["ui_history"]),
        next_cid,
        gr.update(choices=get_sidebar_choices(), value=next_cid),
        next_data.get("latest_plot"),
    )


def clear_all_chats():
    chat_store.clear()
    new_cid, new_data = create_new_chat()
    return (
        list(new_data["ui_history"]),
        new_cid,
        gr.update(choices=get_sidebar_choices(), value=new_cid),
        None,
    )


sky_theme = gr.themes.Soft(
    primary_hue=gr.themes.colors.sky,
    secondary_hue=gr.themes.colors.blue,
)

CUSTOM_CSS = """
.header-banner {
    background: linear-gradient(135deg, #e0f2fe 0%, #bae6fd 100%);
    border: 1px solid #7dd3fc;
    border-radius: 12px;
    padding: 18px 22px;
    margin-bottom: 12px;
}
.header-banner h1 {
    color: #0369a1;
    margin: 0 0 6px 0;
    font-size: 1.55rem;
}
.header-banner p {
    color: #0c4a6e;
    margin: 0;
    font-size: 0.95rem;
}
"""

initial_cid, _ = create_new_chat()

with gr.Blocks(
    title="LLM 기반 자동 데이터분석 시스템",
    theme=sky_theme,
    css=CUSTOM_CSS,
) as demo:
    current_chat_state = gr.State(value=initial_cid)

    gr.HTML(
        """
        <div class="header-banner">
            <h1>LLM 기반 자동 데이터분석 시스템</h1>
            <p>멀티턴 대화 기억과 실시간 함수 호출(Tool Calling)을 결합해 복잡한 분석 작업을 대화로 처리합니다.</p>
        </div>
        """
    )

    with gr.Row():
        with gr.Column(scale=1, min_width=240):
            new_chat_btn = gr.Button("+ 새 대화 시작", variant="primary")
            with gr.Row():
                delete_chat_btn = gr.Button("현재 대화 삭제", variant="secondary", size="sm")
                clear_all_btn = gr.Button("전체 삭제", variant="stop", size="sm")

            gr.Markdown("### 대화 기록")
            chat_list = gr.Radio(
                choices=get_sidebar_choices(),
                value=initial_cid,
                label="저장된 대화 목록",
                interactive=True,
            )

        with gr.Column(scale=4):
            chatbot = gr.Chatbot(
                label="분석 어시스턴트",
                height=440,
            )
            with gr.Row():
                msg_input = gr.Textbox(
                    placeholder="Auto MPG 분석이나 비선형회귀 그래프를 요청해 보세요... (예: 무게 3000 비선형회귀 그래프 그려줘)",
                    show_label=False,
                    scale=8,
                )
                send_btn = gr.Button("전송", variant="primary", scale=1)

            gr.Examples(
                examples=[
                    "Auto MPG 데이터로 선형회귀랑 비선형회귀 성능 비교하고 그래프 그려줘",
                    "무게(Weight)가 3000일 때 연비(MPG) 예측하고 비선형회귀 그래프 보여줘",
                    "방금 비선형회귀 예측값 기억해? 그거랑 선형회귀 차이 알려줘",
                ],
                inputs=msg_input,
                label="빠른 테스트 예시",
            )

            plot_output = gr.Image(
                label="비선형회귀 분석 그래프",
                type="pil",
                interactive=False,
            )

    send_btn.click(
        fn=send_message,
        inputs=[msg_input, current_chat_state],
        outputs=[msg_input, chatbot, current_chat_state, chat_list, plot_output],
    )
    msg_input.submit(
        fn=send_message,
        inputs=[msg_input, current_chat_state],
        outputs=[msg_input, chatbot, current_chat_state, chat_list, plot_output],
    )
    new_chat_btn.click(
        fn=start_new_chat,
        inputs=[],
        outputs=[chatbot, current_chat_state, chat_list, plot_output],
    )
    delete_chat_btn.click(
        fn=delete_current_chat,
        inputs=[current_chat_state],
        outputs=[chatbot, current_chat_state, chat_list, plot_output],
    )
    clear_all_chats.click(
        fn=clear_all_chats,
        inputs=[],
        outputs=[chatbot, current_chat_state, chat_list, plot_output],
    )
    chat_list.change(
        fn=select_chat,
        inputs=[chat_list, current_chat_state],
        outputs=[chatbot, current_chat_state, plot_output],
    )

port = int(os.environ.get("PORT", 7860))

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=port,
    )
