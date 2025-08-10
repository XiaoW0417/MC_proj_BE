import streamlit as st
import json
import re
import tempfile
import textwrap
import subprocess
import pandas as pd
import ollama
from typing import Dict
import os
from zhipuai import ZhipuAI

os.environ["ZHIPUAI_API_KEY"] = "your api"
zhipu_client = ZhipuAI()

model_options = ["deepseek-r1:8b", "qwen3:8b", "llama3.1:8b", "gemma3:latest", "glm-4"]  # 新增 glm-4 选项


def summarize_df(df: pd.DataFrame) -> dict:
    summary = {
        "nrows": len(df),
        "columns": list(df.columns),
        "dtypes": {c: str(df[c].dtype) for c in df.columns},
        "head": df.head(5).to_dict(orient="records"),
        "describe": df.describe(include="all").to_dict(),
        "unique_values": {}
    }

    for col in df.columns:
        unique_vals = df[col].dropna().unique()
        summary["unique_values"][col] = {
            "unique_values": unique_vals.tolist(),
        }

    return summary


def extract_code_and_explanation(text: str) -> dict:
    """处理包含真实换行符的JSON响应"""

    # 尝试直接解析（适用于标准JSON）
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # 清理代码块标记
    cleaned = text.strip()
    cleaned = re.sub(r'^```(json)?|```$', '', cleaned, flags=re.MULTILINE).strip()

    if cleaned.startswith('{') and cleaned.endswith('}'):
        try:
            fixed = re.sub(
                r'"code"\s*:\s*"(.*?)"\s*(,|\})',
                lambda m: '"code":"' + m.group(1).replace(chr(10), "\\n").replace(chr(13), "\\r") + '"' + m.group(2),
                cleaned,
                flags=re.DOTALL
            )
            return json.loads(fixed)
        except json.JSONDecodeError as e:
            print(f"[修复JSON失败] {e}")

    # 备选方案：用正则提取
    code_match = re.search(r'"code"\s*:\s*"(.*?)"(?=\s*[,}])', cleaned, re.DOTALL)
    explanation_match = re.search(r'"explanation"\s*:\s*"(.*?)"(?=\s*[}])', cleaned, re.DOTALL)

    return {
        "code": code_match.group(1).replace('\\n', '\n') if code_match else "",
        "explanation": explanation_match.group(1).replace('\\n', '\n') if explanation_match else ""
    }

def ask_llm_for_code(model: str, data_summary: dict, question: str, history_summary: str = "") -> Dict[str, str]:
    system_prompt = (
        "你的任务是：\n"
        "1. 编写一段 Python 代码，用于分析CSV文件，变量 csv_path 已定义，"
        "请直接使用该变量读取CSV文件，且不要重新定义或导入任何数据。\n"
        "2. 根据用户需求进行数据分析，可以通过绘图或打印相关指标完成任务，画图时注意标签无法正常显示的情况。"
        "代码中不应包含任何返回值，仅做展示和分析。\n"
        "3. 必须严格只返回JSON字符串，格式如下：\n"
        "   {\n"
        "       \"code\": \"你的 Python 代码字符串，换行使用 \\n 转义，代码中使用双引号，"
        "f-string 必须使用双引号包裹，且代码内的双引号必须保留且不要被错误转义。\",\n"
        "       \"explanation\": \"对代码的简短说明，也必须是字符串\"\n"
        "   }\n"
        "4. 代码字符串中，所有换行必须用 '\\\\n' 转义，所有双引号必须保留，"
        "请不要使用单引号包裹代码或说明，避免出现类似 print(f'') 这种情况。\n"
        "5. 严禁输出任何除JSON之外的文字。\n"
        "6. 无法完成任务时，返回空 code 字符串和合理 explanation。\n"
        f"数据摘要：{json.dumps(data_summary)}\n"
        f"用户问题：{question}\n"
        f"历史对话：{history_summary}\n"
        "请严格按照上述要求，直接输出JSON格式。"
    )

    user_content = json.dumps({
        "data_summary": data_summary,
        "history": history_summary,
        "question": question
    }, ensure_ascii=False)

    partial_text = ""
    chunks = []

    output_placeholder = st.empty()
    code_placeholder = st.empty()
    explanation_placeholder = st.empty()

    if model == "glm-4":
        resp = zhipu_client.chat.completions.create(
            model="glm-4",
            messages=[{"role": "user", "content": system_prompt}],
            top_p=0.7,
            temperature=0.9,
            stream=True,
            max_tokens=2000,
        )
        output_placeholder.text("模型推理中...\n")
        for chunk in resp:
            content_piece = getattr(chunk.choices[0].delta, "content", "")
            partial_text += content_piece
            chunks.append(content_piece)
            output_placeholder.text("".join(chunks))
    else:
        resp = ollama.chat(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content}
            ],
            stream=True
        )
        output_placeholder.text("模型推理中...\n")
        for chunk in resp:
            content_piece = chunk.get("message", {}).get("content", "")
            partial_text += content_piece
            chunks.append(content_piece)
            output_placeholder.text("".join(chunks))

    result = extract_code_and_explanation(partial_text)
    code_placeholder.code(result.get("code", ""))
    explanation_placeholder.text(f"代码说明:\n{result.get('explanation', '')}")

    return result



def execute_code(user_code: str, csv_path: str):
    user_code = user_code.replace(
        "plt.show()",
        "plot_path = os.path.join(os.path.dirname(__file__), 'output_plot.png')\nplt.savefig(plot_path)\nplt.close()"
    )

    wrapper = f"""
import matplotlib.pyplot as plt
import os
csv_path = r'''{csv_path}'''
import matplotlib.pyplot as plt
import pandas as pd
import sys
import traceback

{user_code}
"""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".py", mode="w", encoding="utf-8") as tmp_file:
        tmp_file.write(textwrap.dedent(wrapper))
        tmp_file_path = tmp_file.name

    # 用 subprocess.Popen 方便捕获实时输出
    proc = subprocess.Popen(
        ["python", tmp_file_path],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace"
    )

    stdout_lines = []
    stderr_lines = []

    out_placeholder = st.empty()
    err_placeholder = st.empty()

    # 实时读取输出流，边读边显示
    while True:
        out_line = proc.stdout.readline()
        err_line = proc.stderr.readline()
        if out_line:
            stdout_lines.append(out_line)
            out_placeholder.text("".join(stdout_lines))
        if err_line:
            stderr_lines.append(err_line)
            err_placeholder.text("错误信息:\n" + "".join(stderr_lines))
        if out_line == '' and err_line == '' and proc.poll() is not None:
            break

    return proc.returncode, "".join(stdout_lines), "".join(stderr_lines), tmp_file_path

def main():
    st.title("基于 Ollama 的交互式 Python 数据分析")

    st.sidebar.header("设置")
    model = st.sidebar.selectbox("选择模型", model_options, index=0, key="model_select")

    uploaded_file = st.sidebar.file_uploader("上传CSV文件", type=["csv"])

    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            st.sidebar.success(f"已成功加载CSV，行数: {len(df)}，列数: {len(df.columns)}")
        except Exception as e:
            st.sidebar.error(f"CSV读取失败: {e}")
            return
    else:
        st.info("请上传一个CSV文件以开始。")
        return

    summary = summarize_df(df)

    # 初始化历史和图像路径存储
    if "history" not in st.session_state:
        st.session_state.history = []
    if "plot_path" not in st.session_state:
        st.session_state.plot_path = None
    if "last_question" not in st.session_state:
        st.session_state.last_question = ""
    if "last_model" not in st.session_state:
        st.session_state.last_model = model

    question = st.text_input("请输入问题，回车提交", key="question_input")

    # 当用户切换模型或问题变化时，清理之前的图片和状态
    if (question != st.session_state.last_question) or (model != st.session_state.last_model):
        # 删除旧图片文件
        if st.session_state.plot_path and os.path.exists(st.session_state.plot_path):
            try:
                os.remove(st.session_state.plot_path)
            except Exception as e:
                st.warning(f"删除旧图片失败: {e}")
        st.session_state.plot_path = None
        # 可以选择清空历史或者保留，这里保留
        st.session_state.last_question = question
        st.session_state.last_model = model

    if question:
        history_summary = "\n".join(
            [f"Q{i+1}: {h['question']} => {'成功' if h['success'] else '失败'}" for i, h in enumerate(st.session_state.history)]
        )

        with st.spinner("模型推理中..."):
            # print(summary)
            gen = ask_llm_for_code(model, summary, question, history_summary)

        success = False
        err = ""
        out = ""

        for attempt in range(5):
            with st.spinner(f"执行代码，尝试第{attempt+1}次..."):
                code_ret, out, err, tmp_file_path = execute_code(gen.get("code", ""), uploaded_file.name)
                plot_path = os.path.join(os.path.dirname(tmp_file_path), "output_plot.png")
                if os.path.exists(plot_path):
                    st.session_state.plot_path = plot_path
                    with open(plot_path, "rb") as f:
                        st.image(f.read(), caption="模型生成的图形")
            if code_ret == 0 and gen.get("code", "").strip() != "":
                success = True
                st.success("代码执行成功")
                st.text_area("执行输出", out, height=200)
                break
            else:
                st.error(f"执行错误,尝试第{attempt+1}次:\n{err}")
                feedback = (
                    f"上次代码执行失败，错误信息：,必须严格只返回JSON字符串{err}\n"
                    "你之前提供的代码有误,切记csv_path已存在,且严格返回json字符串，请修复代码，保持代码有效，无需返回值，只做打印或绘图。"
                )
                gen = ask_llm_for_code(model, summary, feedback, history_summary)
                if gen.get("explanation", ""):
                    st.text_area("代码说明", gen.get("explanation", ""), height=100)

        if not success:
            st.error("多次修复失败，停止尝试")

        st.session_state.history.append({
            "question": question,
            "code": gen.get("code", ""),
            "success": success,
            "output": out,
            "error": err,
            "explanation": gen.get("explanation", "")
        })

    # 显示历史
    if st.session_state.history:
        st.markdown("## 交互历史")
        for i, h in enumerate(st.session_state.history):
            st.markdown(f"**Q{i+1}:** {h['question']}")
            st.code(h["code"])
            if h["explanation"]:
                st.write(f"代码说明: {h['explanation']}")
            if h["success"]:
                st.success("执行成功")
                st.text_area("执行输出", h["output"], height=150)
            else:
                st.error("执行失败")
                st.text_area("错误信息", h["error"], height=150)


if __name__ == "__main__":
    main()