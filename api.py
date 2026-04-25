from fastapi import FastAPI, Query
from sse_starlette.sse import EventSourceResponse
from agent import run_survey_stream, clear_all_knowledge_collections
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="Auto-Survey Agent API", description="多智能体文献综述生成系统")

@app.get("/")
def root():
    return {"message": "Auto-Survey Agent API is running. Use GET /generate_survey?topic=xxx"}

@app.get("/generate_survey")
async def generate_survey(
    topic: str = Query(..., description="研究主题"),
    session_id: str = Query("", description="会话ID（可选，用于隔离知识库）")
):
    """
    流式生成文献综述。
    返回 Server-Sent Events (SSE) 流。
    """
    return EventSourceResponse(run_survey_stream(topic, session_id=session_id or None))

@app.delete("/clear_knowledge")
def clear_knowledge():
    """清空知识库（用于新主题或重置）"""
    try:
        deleted = clear_all_knowledge_collections()
        return {"status": "success", "message": f"知识库已清空，共删除 {deleted} 个集合"}
    except Exception as e:
        return {"status": "error", "message": str(e)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)