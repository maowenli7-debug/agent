import streamlit as st
import requests
import json
import subprocess
import sys
import time
from pathlib import Path

API_BOOT_LOG_FILE = "api_boot.log"
API_RETRY_INTERVAL_SECONDS = 5.0


def _is_api_healthy(api_url: str, timeout: float = 1.0) -> bool:
    try:
        resp = requests.get(f"{api_url}/", timeout=timeout)
        return resp.status_code == 200
    except Exception:
        return False


def _start_local_api_if_needed(api_url: str = "http://localhost:8000") -> bool:
    """若本地后端未启动，则自动在后台拉起 api.py。"""
    if _is_api_healthy(api_url):
        return True

    project_dir = Path(__file__).resolve().parent
    api_file = project_dir / "api.py"
    boot_log_path = project_dir / API_BOOT_LOG_FILE

    now = time.time()
    last_attempt = float(st.session_state.get("api_last_auto_start_ts", 0.0))
    should_retry = (now - last_attempt) >= API_RETRY_INTERVAL_SECONDS

    # 周期性重试，避免一次失败后永久不再启动
    if should_retry:
        st.session_state.api_last_auto_start_ts = now
        with open(boot_log_path, "w", encoding="utf-8") as log_file:
            log_file.write("")
        subprocess.Popen(
            [sys.executable, str(api_file)],
            cwd=str(project_dir),
            stdout=open(boot_log_path, "a", encoding="utf-8"),
            stderr=subprocess.STDOUT
        )

    # 给后端一点启动时间
    for _ in range(10):
        if _is_api_healthy(api_url):
            return True
        time.sleep(0.4)

    return False

# 页面配置
st.set_page_config(
    page_title="Auto-Survey Agent",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 自定义 CSS 美化
st.markdown("""
<style>
    .stTextInput > div > div > input {
        font-size: 1.1rem;
    }
    .report-box {
        background-color: #f8f9fa;
        border-radius: 10px;
        padding: 1.5rem;
        border-left: 5px solid #4CAF50;
        margin: 1rem 0;
    }
    .agent-node {
        background-color: #e9ecef;
        border-radius: 8px;
        padding: 0.5rem 1rem;
        margin: 0.3rem 0;
        font-family: monospace;
        font-size: 0.9rem;
    }
    .score-badge {
        background-color: #FFD700;
        color: #000;
        border-radius: 20px;
        padding: 0.2rem 0.8rem;
        font-weight: bold;
        display: inline-block;
    }
    .stButton button {
        background-color: #4CAF50;
        color: white;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# 侧边栏配置
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/robot.png", width=80)
    st.title("⚙️ 配置")
    api_url = st.text_input("API 服务地址", value="http://localhost:8000")
    api_ready = _start_local_api_if_needed(api_url)
    if api_ready:
        st.success("后端状态: 已连接")
    else:
        st.warning("后端状态: 未连接（自动启动失败，请手动运行 python api.py）")
        if st.button("🔁 重试自动启动后端", use_container_width=True):
            st.session_state.api_last_auto_start_ts = 0.0
            st.rerun()
        boot_log_path = Path(__file__).resolve().parent / API_BOOT_LOG_FILE
        if boot_log_path.exists():
            try:
                error_log = boot_log_path.read_text(encoding="utf-8").strip()
                if error_log:
                    st.caption("自动启动日志（最近一次）:")
                    st.code(error_log)
            except Exception:
                pass
    if st.button("🧹 清空知识库", use_container_width=True):
        try:
            resp = requests.delete(f"{api_url}/clear_knowledge")
            if resp.status_code == 200:
                st.success("知识库已清空")
            else:
                st.error(f"清空失败: {resp.text}")
        except Exception as e:
            st.error(f"连接失败: {e}")
    st.markdown("---")
    st.caption("Auto-Survey Agent v1.0")
    st.caption("多智能体文献综述生成系统")

# 主界面
st.title("📚 Auto-Survey Agent")
st.markdown("**多智能体协作 · 实时文献综述生成**")

topic = st.text_input(
    "请输入研究主题",
    placeholder="例如: 大模型在医疗问答中的应用现状",
    label_visibility="collapsed"
)

col1, col2 = st.columns([1, 5])
with col1:
    generate_btn = st.button("🚀 生成综述", type="primary", disabled=not topic)

# 初始化 session_state 中的累积变量
if "log_html" not in st.session_state:
    st.session_state.log_html = ""
if "report_md" not in st.session_state:
    st.session_state.report_md = ""
if "score_html" not in st.session_state:
    st.session_state.score_html = ""

# 显示两个区域
log_placeholder = st.container()
report_placeholder = st.empty()
score_placeholder = st.empty()

if generate_btn:
    # 清空旧数据
    st.session_state.log_html = ""
    st.session_state.report_md = ""
    st.session_state.score_html = ""
    # 立即刷新占位符
    log_placeholder.markdown("**📡 执行日志**")
    report_placeholder.markdown("**📄 实时报告预览**")
    score_placeholder.markdown("")

    try:
        response = requests.get(
            f"{api_url}/generate_survey",
            params={"topic": topic},
            stream=True,
            timeout=300
        )
        if response.status_code != 200:
            st.error(f"API 错误: {response.status_code}")
            st.stop()

        current_event = None
        seen_node_events = set()
        for line in response.iter_lines():
            if line:
                line_str = line.decode('utf-8')
                if line_str.startswith("event:"):
                    current_event = line_str.split(":", 1)[1].strip()
                elif line_str.startswith("data:"):
                    data_str = line_str.split(":", 1)[1].strip()
                    try:
                        data = json.loads(data_str)
                        if current_event == "node":
                            # 追加日志
                            node_name = data.get("node", "unknown")
                            content = data.get("content", "")
                            dedupe_key = f"{node_name}::{content}"
                            if dedupe_key in seen_node_events:
                                continue
                            seen_node_events.add(dedupe_key)
                            st.session_state.log_html += f'<div class="agent-node">🤖 <strong>{node_name}</strong><br>{content}</div>'
                            with log_placeholder:
                                st.markdown(st.session_state.log_html, unsafe_allow_html=True)
                        elif current_event == "report":
                            st.session_state.report_md = data.get("report", "")
                            report_placeholder.markdown(st.session_state.report_md)
                        elif current_event == "score":
                            score_val = data.get("score", 0)
                            st.session_state.score_html = f'<div>📊 <span class="score-badge">评分: {score_val}/10</span></div>'
                            score_placeholder.markdown(st.session_state.score_html, unsafe_allow_html=True)
                        elif current_event == "error":
                            st.error(f"后端错误: {data.get('message', '未知错误')}")
                        elif current_event == "done":
                            st.success("✅ 综述生成完成")
                    except json.JSONDecodeError:
                        pass
    except requests.exceptions.Timeout:
        st.error("请求超时：后端处理时间过长，请检查后端日志。")
    except Exception as e:
        st.error(f"请求失败: {e}")
else:
    # 未点击按钮时，显示提示信息（如果之前有结果也会显示）
    if st.session_state.report_md:
        with log_placeholder:
            st.markdown(st.session_state.log_html, unsafe_allow_html=True)
        report_placeholder.markdown(st.session_state.report_md)
        if st.session_state.score_html:
            score_placeholder.markdown(st.session_state.score_html, unsafe_allow_html=True)
    else:
        st.info("👈 在左侧输入研究主题，点击「生成综述」开始")
        # --- 在 app.py 底部追加这段代码 ---
        # 如果存在已生成的报告，则显示下载按钮
if st.session_state.report_md:
    st.markdown("---")
    st.download_button(
        label="💾 下载综述报告 (Markdown文件)",
        data=st.session_state.report_md,
        file_name=f"文献综述_{topic if topic else '未命名'}.md",
        mime="text/markdown",
        type="primary"
    )