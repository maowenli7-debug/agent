from typing import Annotated, List, Dict, Any, Optional
from typing_extensions import TypedDict
from langgraph.graph.message import add_messages
from dotenv import load_dotenv
from langchain_deepseek import ChatDeepSeek
import os
import json
import hashlib
import time
import traceback
from datetime import datetime
from langgraph.graph import StateGraph, END
from tavily import TavilyClient
import chromadb
from sentence_transformers import SentenceTransformer
import numpy as np

load_dotenv()

# ==================== 初始化 Tavily 和向量库 ====================
tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

# embedding 模型采用懒加载，避免服务启动时因网络问题直接失败
embedding_model = None
embedding_fallback_enabled = False
EMBEDDING_DIM = 384

# Chroma 持久化向量库
chroma_client = chromadb.PersistentClient(path="./chroma_db")


def get_collection_name(topic: str, session_id: Optional[str] = None) -> str:
    """为每次调研生成隔离的知识库名称，避免跨主题污染。"""
    identity = (session_id or topic or "default").strip().lower()
    digest = hashlib.md5(identity.encode("utf-8")).hexdigest()[:16]
    return f"survey_knowledge_{digest}"


def get_collection(collection_name: str):
    return chroma_client.get_or_create_collection(
        name=collection_name,
        embedding_function=None
    )


def clear_all_knowledge_collections() -> int:
    """清空所有 Auto-Survey 创建的知识库集合。"""
    deleted = 0
    for collection_info in chroma_client.list_collections():
        name = collection_info.name if hasattr(collection_info, "name") else str(collection_info)
        if name == "survey_knowledge" or name.startswith("survey_knowledge_"):
            chroma_client.delete_collection(name=name)
            deleted += 1
    return deleted


def safe_log(message: str):
    """避免 Windows 终端编码导致日志打印中断。"""
    try:
        print(message)
    except UnicodeEncodeError:
        sanitized = message.encode("gbk", errors="ignore").decode("gbk", errors="ignore")
        print(sanitized)


def get_embedding_model():
    """按需加载 embedding 模型；失败时切换到离线兜底。"""
    global embedding_model, embedding_fallback_enabled
    if embedding_model is not None or embedding_fallback_enabled:
        return embedding_model
    try:
        embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        safe_log("embedding 模型加载成功：all-MiniLM-L6-v2")
    except Exception as e:
        embedding_fallback_enabled = True
        safe_log(f"embedding 模型加载失败，切换离线兜底向量：{e}")
    return embedding_model


def _fallback_embedding(text: str, dim: int = EMBEDDING_DIM) -> list:
    """
    离线哈希向量：保证在无网络/模型不可用时仍可写入向量库并完成流程。
    向量语义能力较弱，仅作为可用性兜底。
    """
    vec = np.zeros(dim, dtype=np.float32)
    tokens = text.split()
    if not tokens:
        return vec.tolist()
    for token in tokens:
        digest = hashlib.md5(token.encode("utf-8")).hexdigest()
        idx = int(digest[:8], 16) % dim
        sign = -1.0 if int(digest[8:16], 16) % 2 else 1.0
        vec[idx] += sign
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm
    return vec.tolist()


def encode_text(text: str) -> list:
    model = get_embedding_model()
    if model is not None:
        return model.encode(text).tolist()
    return _fallback_embedding(text)


def is_debug_stream_enabled() -> bool:
    return os.getenv("DEBUG_STREAM", "").strip().lower() in {"1", "true", "yes", "on"}


def get_debug_log_path() -> str:
    return os.getenv("DEBUG_STREAM_LOG", "debug_stream.log")


def write_debug_log(message: str):
    if not is_debug_stream_enabled():
        return
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{timestamp}] {message}\n"
    try:
        with open(get_debug_log_path(), "a", encoding="utf-8") as f:
            f.write(line)
    except Exception as e:
        safe_log(f"调试日志写入失败: {e}")


def wrap_node_with_debug(node_name: str, node_fn):
    """为节点增加耗时与异常堆栈日志。"""
    def wrapped(state: AgentState):
        if is_debug_stream_enabled():
            write_debug_log(
                f"node={node_name} start topic={state.get('topic', '')} "
                f"iteration={state.get('iteration', 0)} current_task_index={state.get('current_task_index', 0)}"
            )
        started_at = time.perf_counter()
        try:
            result = node_fn(state)
            if is_debug_stream_enabled():
                elapsed_ms = int((time.perf_counter() - started_at) * 1000)
                next_action = result.get("next_action", "") if isinstance(result, dict) else ""
                write_debug_log(
                    f"node={node_name} end elapsed_ms={elapsed_ms} next_action={next_action}"
                )
            return result
        except Exception:
            elapsed_ms = int((time.perf_counter() - started_at) * 1000)
            if is_debug_stream_enabled():
                write_debug_log(
                    f"node={node_name} error elapsed_ms={elapsed_ms}\n{traceback.format_exc()}"
                )
            raise

    return wrapped

# ==================== 1. 定义 State ====================
class AgentState(TypedDict):
    messages: Annotated[List[Dict[str, str]], add_messages]
    topic: str
    sub_tasks: List[str]
    current_task_index: int
    task_phase: str
    next_action: str
    intermediate_results: Dict[str, Any]
    final_report: str
    query: str
    iteration: int
    max_iterations: int
    review_feedback: str
    report_score: float
    collection_name: str

# ==================== 2. 初始化大模型 ====================
llm = ChatDeepSeek(
    model="deepseek-chat",
    temperature=0.3,
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    timeout=60  # 增加超时时间
)

# ==================== 3. 辅助函数 ====================
def chunk_text(text, chunk_size=500, overlap=100):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i:i+chunk_size])
        if chunk.strip():
            chunks.append(chunk)
    return chunks

def add_to_knowledge_base(task_name, search_results_text, task_index, collection_name: str):
    collection = get_collection(collection_name)
    chunks = chunk_text(search_results_text)
    for i, chunk in enumerate(chunks):
        embedding = encode_text(chunk)
        doc_id = f"task_{task_index}_chunk_{i}"
        collection.upsert(
            ids=[doc_id],
            embeddings=[embedding],
            metadatas=[{"task": task_name, "task_index": task_index, "chunk_index": i}],
            documents=[chunk]
        )
    safe_log(f"已存储 {len(chunks)} 个文本块到知识库（任务：{task_name}）")

# ==================== 4. 节点函数 ====================
def supervisor_node(state: AgentState):
    """分解或重新分解子任务，并清空旧知识库"""
    #    collection.delete(where={})
    #    print("🧹 已清空历史知识库，重新搜索。")
    #except Exception:
    #    pass

    topic = state["topic"]
    feedback = state.get("review_feedback", "")
    iteration = state.get("iteration", 0)
    max_iter = state.get("max_iterations", 3)

    if iteration >= max_iter:
        return {"next_action": "end", "messages": [{"role": "assistant", "content": f"已达到最大迭代次数 {max_iter}，停止改进。"}]}

    if feedback:
        decompose_prompt = f"""之前生成的文献综述质量评分为 {state.get('report_score', 0)}，评审反馈如下：
{feedback}

请根据反馈，重新将主题「{topic}」分解为 3~5 个更精准的子任务，弥补之前报告的不足。输出 JSON 格式：{{"sub_tasks": ["子任务1", "子任务2", ...]}}
"""
    else:
        decompose_prompt = f"""你是一个学术研究助手。请将以下研究主题分解为 3~5 个具体的子任务，每个子任务应是一个独立的调研方向。
主题：{topic}

输出 JSON：{{"sub_tasks": ["子任务1", "子任务2", ...]}}
"""

    response = llm.invoke([{"role": "user", "content": decompose_prompt}])
    try:
        content = response.content
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0]
        elif "```" in content:
            content = content.split("```")[1].split("```")[0]
        result = json.loads(content.strip())
        sub_tasks = result.get("sub_tasks", [])
    except:
        sub_tasks = [
            f"{topic}的研究背景与意义",
            f"{topic}的核心方法与技术",
            f"{topic}的应用案例与效果评估",
            f"{topic}的挑战与未来趋势"
        ]

    msg = "已将主题分解为以下子任务：\n" + "\n".join(f"{i+1}. {t}" for i, t in enumerate(sub_tasks))
    return {
        "sub_tasks": sub_tasks,
        "task_phase": "planning",
        "current_task_index": 0,
        "next_action": "execute",
        "intermediate_results": {},
        "final_report": "",
        "review_feedback": "",
        "messages": [{"role": "assistant", "content": msg}]
    }

def executor_node(state: AgentState):
    """搜索每个子任务并存入向量库"""
    idx = state["current_task_index"]
    sub_tasks = state["sub_tasks"]
    if idx < len(sub_tasks):
        current_task = sub_tasks[idx]
        try:
            search_result = tavily.search(query=current_task, max_results=3)
            results = search_result.get("results", [])
            if results:
                results_text = ""
                for i, res in enumerate(results, 1):
                    title = res.get("title", "无标题")
                    content = res.get("content", "无摘要")
                    results_text += f"{i}. {title}\n   {content}\n\n"
            else:
                results_text = "未找到相关结果。"
        except Exception as e:
            results_text = f"搜索出错：{str(e)}"

        try:
            add_to_knowledge_base(current_task, results_text, idx, state["collection_name"])
        except Exception as e:
            results_text += f"\n\n[知识库存储失败] {str(e)}"

        intermediate = state.get("intermediate_results", {})
        intermediate[current_task] = results_text

        new_idx = idx + 1
        next_action = "execute" if new_idx < len(sub_tasks) else "synthesize"

        msg = f"已完成子任务 {idx+1}/{len(sub_tasks)}：{current_task}"
        return {
            "current_task_index": new_idx,
            "intermediate_results": intermediate,
            "next_action": next_action,
            "messages": [{"role": "assistant", "content": msg}]
        }
    else:
        return {"next_action": "synthesize"}

def synthesis_node(state: AgentState):
    """从向量库中提取所有文档，进行聚类总结（增加异常捕获）"""
    safe_log("进入 synthesis_node")
    collection = get_collection(state["collection_name"])
    all_docs = collection.get()
    if not all_docs or not all_docs['documents']:
        safe_log("知识库为空")
        return {"next_action": "write", "messages": [{"role": "assistant", "content": "知识库为空，跳过总结。"}]}

    documents = all_docs['documents']
    grouped = {}
    for doc, meta in zip(documents, all_docs['metadatas']):
        task = meta.get('task', '未知')
        if task not in grouped:
            grouped[task] = []
        grouped[task].append(doc)

    summary_parts = []
    for task, texts in grouped.items():
        combined = "\n".join(texts[:3])
        prompt = f"""请总结以下关于「{task}」的研究资料的核心观点（200字以内）：
{combined}
"""
        try:
            safe_log(f"正在调用 LLM 总结任务：{task}")
            resp = llm.invoke([{"role": "user", "content": prompt}])
            safe_log("总结成功")
            summary_parts.append(f"## {task}\n{resp.content}")
        except Exception as e:
            safe_log(f"LLM 调用失败: {e}")
            summary_parts.append(f"## {task}\n（总结失败：{str(e)}）")

    final_summary = "\n\n".join(summary_parts)
    safe_log("synthesis_node 完成")
    return {
        "final_report": final_summary,
        "next_action": "write",
        "messages": [{"role": "assistant", "content": "已对搜索结果进行聚类总结，准备生成正式报告。"}]
    }

def writer_node(state: AgentState):
    """根据总结生成正式文献综述报告（增加异常捕获）"""
    safe_log("进入 writer_node")
    summary = state.get("final_report", "")
    topic = state["topic"]
    prompt = f"""你是一位专业的学术写作者。请根据以下对「{topic}」的聚类总结，撰写一份完整的文献综述报告。

    【必须严格遵守的高分要求】：
    1. **结构完整**：必须包含引言、分章节深入讨论（核心技术、应用、评估指标、挑战等）、结论与展望。
    2. **强制具体引用**：严禁使用“根据资料显示”、“研究表明”等模糊表述。必须直接引用聚类总结中出现的具体“文献标题”。正确示范：“如文献《XXX》中所指出的...”。
    3. **深度分析**：禁止泛泛而谈，必须深入剖析技术难点或具体痛点。

    聚类总结：
    {summary}

    请输出Markdown格式的报告。
    """
    try:
        safe_log("正在调用 LLM 生成报告...")
        response = llm.invoke([{"role": "user", "content": prompt}])
        report = response.content
        safe_log("报告生成成功")
    except Exception as e:
        safe_log(f"报告生成失败: {e}")
        report = f"报告生成失败：{str(e)}"
    return {
        "final_report": report,
        "next_action": "review",
        "messages": [{"role": "assistant", "content": "报告撰写完成，进入评审环节。"}]
    }

def reviewer_node(state: AgentState):
    """评审报告，给出评分和反馈（增加异常捕获）"""
    safe_log("进入 reviewer_node")
    report = state.get("final_report", "")
    if not report:
        return {
            "review_feedback": "未生成报告，请先生成。",
            "report_score": 0.0,
            "next_action": "write"
        }

    prompt = f"""你是一位严谨的学术评审专家。请对以下文献综述报告进行评审，从完整性、逻辑性、深度、引用充分性四个维度打分（每项0-10分），并给出总分（0-10分）。

    【重要评审原则 - 必须遵守】：
    由于底层数据来源于搜索引擎的摘要，请基于报告**是否充分引用了材料中的具体“文献标题”**来给出“引用充分性”的高分，**绝对不要强求必须包含具体的作者或年份**。如果引用了具体标题且分析深入，请大胆给出 7.5 以上的高分。同时提出具体的改进建议。

    报告内容：
    {report}

    请严格按照以下 JSON 格式输出：
    {{"scores": {{"完整性": x, "逻辑性": x, "深度": x, "引用充分性": x}}, "total_score": x.x, "feedback": "改进建议"}}
    """
    try:
        safe_log("正在调用 LLM 评审报告...")
        response = llm.invoke([{"role": "user", "content": prompt}])
        content = response.content
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0]
        elif "```" in content:
            content = content.split("```")[1].split("```")[0]
        result = json.loads(content.strip())
        total_score = float(result.get("total_score", 0))
        feedback = result.get("feedback", "无具体反馈")
        safe_log(f"评审完成，总分：{total_score}")
    except Exception as e:
        total_score = 3.0
        feedback = f"评审结果解析失败，已按低分处理并触发改进。错误：{str(e)}"
        safe_log(f"评审出错: {e}")

    next_action = "end" if total_score >= 7.0 else "decompose"
    return {
        "report_score": total_score,
        "review_feedback": feedback,
        "next_action": next_action,
        "iteration": state.get("iteration", 0) + 1,
        "messages": [{"role": "assistant", "content": f"Reviewer 评分：{total_score}/10\n反馈：{feedback}\n下一步：{'结束' if next_action=='end' else '返回 supervisor 改进'}"}]
    }

def router(state: AgentState) -> str:
    action = state.get("next_action", "end")
    if action == "decompose":
        return "supervisor"
    elif action == "execute":
        return "executor"
    elif action == "synthesize":
        return "synthesis"
    elif action == "write":
        return "writer"
    elif action == "review":
        return "reviewer"
    else:
        return END

# ==================== 5. 构建图 ====================
graph_builder = StateGraph(AgentState)

graph_builder.add_node("supervisor", wrap_node_with_debug("supervisor", supervisor_node))
graph_builder.add_node("executor", wrap_node_with_debug("executor", executor_node))
graph_builder.add_node("synthesis", wrap_node_with_debug("synthesis", synthesis_node))
graph_builder.add_node("writer", wrap_node_with_debug("writer", writer_node))
graph_builder.add_node("reviewer", wrap_node_with_debug("reviewer", reviewer_node))

graph_builder.set_entry_point("supervisor")

graph_builder.add_conditional_edges("supervisor", router)
graph_builder.add_conditional_edges("executor", router)
graph_builder.add_conditional_edges("synthesis", router)
graph_builder.add_conditional_edges("writer", router)
graph_builder.add_conditional_edges("reviewer", router)

graph = graph_builder.compile()

# ==================== 6. 流式运行函数（供 API 调用） ====================
async def run_survey_stream(topic: str, session_id: Optional[str] = None):
    """
    异步生成器，流式返回每个节点的输出。
    用于 FastAPI 的 StreamingResponse。
    """
    collection_name = get_collection_name(topic, session_id=session_id)
    write_debug_log(
        f"stream start topic={topic} session_id={session_id or ''} collection_name={collection_name}"
    )

    # 每次运行前清空当前会话/主题专属知识库，避免同主题历史数据串入
    try:
        get_collection(collection_name).delete(where={})
    except Exception:
        pass

    initial_state = {
        "messages": [
            {"role": "system", "content": "你是一个专业的学术研究助手，负责文献综述自动生成。"},
            {"role": "user", "content": topic}
        ],
        "topic": topic,
        "sub_tasks": [],
        "current_task_index": 0,
        "task_phase": "planning",
        "next_action": "decompose",
        "intermediate_results": {},
        "final_report": "",
        "query": "",
        "iteration": 0,
        "max_iterations": 3

        ,
        "review_feedback": "",
        "report_score": 0.0,
        "collection_name": collection_name
    }

    emitted_node_payloads = set()

    def _normalize_message(content: str) -> str:
        if not isinstance(content, str):
            return ""
        return "\n".join(line.rstrip() for line in content.strip().splitlines())

    def _build_event_key(node_name: str, node_output: dict, content: str) -> str:
        """
        构建稳定去重键，避免同一节点进度被重复推送。
        优先使用结构化进度字段（如 current_task_index / iteration），
        退化时再使用消息文本。
        """
        if node_name == "executor":
            progress = node_output.get("current_task_index")
            return f"{node_name}::progress::{progress}"
        if node_name == "reviewer":
            iteration = node_output.get("iteration")
            score = node_output.get("report_score")
            return f"{node_name}::iteration::{iteration}::score::{score}"
        if node_name == "supervisor":
            tasks = node_output.get("sub_tasks", [])
            return f"{node_name}::tasks::{hash(tuple(tasks))}"
        normalized = _normalize_message(content)
        return f"{node_name}::content::{normalized}"
    try:
        # 使用 astream() 异步执行图，LangGraph 会自动把同步节点放入线程池，释放 FastAPI 事件循环
        async for event in graph.astream(initial_state, stream_mode="updates"):
            if not isinstance(event, dict) or not event:
                continue

            # 某些场景下 event 可能带有历史节点聚合，只取本轮最新节点更新。
            node_name, node_output = list(event.items())[-1]
            if not isinstance(node_output, dict):
                continue

            # 提取消息内容
            if "messages" in node_output and node_output["messages"]:
                last_msg = node_output["messages"][-1]
                content = last_msg.get("content") if isinstance(last_msg, dict) else last_msg.content
                payload_key = _build_event_key(node_name, node_output, content)
                if payload_key not in emitted_node_payloads:
                    emitted_node_payloads.add(payload_key)
                    # Yield 字典格式，sse_starlette 会自动转成 SSE
                    yield {
                        "event": "node",
                        "data": json.dumps({'node': node_name, 'content': content})
                    }

            if node_name == "reviewer" and "report_score" in node_output:
                yield {
                    "event": "score",
                    "data": json.dumps({'score': node_output['report_score']})
                }
            if node_name == "writer" and "final_report" in node_output:
                yield {
                    "event": "report",
                    "data": json.dumps({'report': node_output['final_report']})
                }
    except Exception as e:
        write_debug_log(f"stream error: {traceback.format_exc()}")
        yield {
            "event": "error",
            "data": json.dumps({'message': f'后端执行中断: {str(e)}'})
        }

    write_debug_log(f"stream done topic={topic} session_id={session_id or ''}")
    yield {
        "event": "done",
        "data": json.dumps({'message': '流程完成'})
    }
if __name__ == "__main__":
    # 命令行交互模式（可选）
    from langgraph.checkpoint import MemorySaver
    # 此处保留原 run_demo 函数，但可省略，直接使用流式模式
    safe_log("请通过 api.py 启动服务，或直接调用 run_survey_stream 函数。")