"""
Ecom Competitor Analysis Agent
================================
A multi-agent system for e-commerce competitive analysis.
Demonstrates a Crawler -> Analyst -> Writer pipeline using LangGraph.

Architecture:
  User Query
      |
  [Router] -- "analyze" --> [Crawler] --> [Analyst] --> [Writer] --> Response
      |
   "chat" --> [Chat] --> Response

Setup:
  pip install -r requirements.txt
  cp .env.example .env   # then add your DASHSCOPE_API_KEY
  python main.py
"""

import os
import json
from typing import TypedDict, List, Optional
from dotenv import load_dotenv

from langgraph.graph import StateGraph, START, END
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.chat_models import ChatTongyi

load_dotenv()

# ── LLM ─────────────────────────────────────────────────────────────────────

llm = ChatTongyi(
    model="qwen-plus",
    temperature=0.7,
    dashscope_api_key=os.getenv("DASHSCOPE_API_KEY"),
)

# ── State ────────────────────────────────────────────────────────────────────

class AnalysisState(TypedDict):
    user_query: str           # User's original question
    intent: str               # "analyze" | "chat"
    product_category: str     # Extracted product category
    raw_data: dict            # Simulated crawled competitor data
    analysis: str             # Structured analysis from Analyst
    final_report: str         # Polished report from Writer
    chat_history: List[str]   # Conversation memory


# ── Simulated Data Store ─────────────────────────────────────────────────────
# In production, replace with real web crawling / search API

MOCK_COMPETITOR_DB = {
    "耳机": {
        "competitors": [
            {
                "brand": "索尼 WH-1000XM5",
                "price": 2499,
                "rating": 4.8,
                "review_count": 15000,
                "key_features": ["主动降噪", "30小时续航", "多点连接"],
                "top_complaints": ["佩戴长时间不适", "折叠机构脆弱"],
                "monthly_sales": 8000,
            },
            {
                "brand": "苹果 AirPods Max",
                "price": 4399,
                "rating": 4.6,
                "review_count": 9200,
                "key_features": ["空间音频", "苹果生态无缝切换", "高端材质"],
                "top_complaints": ["价格偏高", "无折叠不便携", "续航一般"],
                "monthly_sales": 4000,
            },
            {
                "brand": "安克 Soundcore Q45",
                "price": 399,
                "rating": 4.5,
                "review_count": 23000,
                "key_features": ["降噪", "50小时续航", "性价比"],
                "top_complaints": ["降噪效果弱于旗舰", "做工略粗糙"],
                "monthly_sales": 20000,
            },
        ],
        "market_insight": "国内耳机市场两极化：索尼/苹果高端占主导，安克主攻性价比下沉市场，中间价位（800-1500）竞争空白明显。",
    },
    "保温杯": {
        "competitors": [
            {
                "brand": "膳魔师 JNL-502",
                "price": 239,
                "rating": 4.7,
                "review_count": 45000,
                "key_features": ["12小时保温", "316不锈钢", "经典设计"],
                "top_complaints": ["盖子设计老旧", "颜色选择少"],
                "monthly_sales": 30000,
            },
            {
                "brand": "Stanley Quencher",
                "price": 320,
                "rating": 4.9,
                "review_count": 88000,
                "key_features": ["大容量(946ml)", "可拆洗", "网红联名"],
                "top_complaints": ["重量较大", "体积大不便携"],
                "monthly_sales": 55000,
            },
        ],
        "market_insight": "保温杯市场正从功能驱动转向颜值/情绪驱动，Stanley的爆红验证了社交媒体驱动购买决策的趋势。",
    },
}


def get_competitor_data(category: str) -> dict:
    """Simulates fetching data from an e-commerce platform."""
    for key, value in MOCK_COMPETITOR_DB.items():
        if key in category or category in key:
            return value
    # Default fallback
    return {
        "competitors": [
            {
                "brand": "头部竞品A",
                "price": 299,
                "rating": 4.6,
                "review_count": 10000,
                "key_features": ["功能1", "功能2"],
                "top_complaints": ["痛点1", "痛点2"],
                "monthly_sales": 5000,
            }
        ],
        "market_insight": f"暂无 {category} 的详细市场数据，以上为示例格式。",
    }


# ── Nodes ────────────────────────────────────────────────────────────────────

# 1. Router: identify intent
router_prompt = ChatPromptTemplate.from_template("""
Classify the user query into one of two intents.
History: {history}
Query: {query}

Return JSON only: {{"intent": "analyze", "product_category": "提取的品类"}}
- "analyze": user wants competitive analysis or market research
- "chat": general conversation, greetings

If intent is "chat", set product_category to "".
""")

def router_node(state: AnalysisState) -> AnalysisState:
    history = "\n".join(state.get("chat_history", [])[-4:])
    try:
        resp = (router_prompt | llm).invoke({
            "history": history,
            "query": state["user_query"]
        })
        data = json.loads(resp.content.strip().strip("```json").strip("```"))
        state["intent"] = data.get("intent", "chat")
        state["product_category"] = data.get("product_category", "")
    except Exception:
        state["intent"] = "chat"
        state["product_category"] = ""
    return state


# 2. Crawler: fetch competitor data
def crawler_node(state: AnalysisState) -> AnalysisState:
    """Fetches competitor data for the given product category."""
    category = state.get("product_category", "")
    print(f"[Crawler] 正在获取 '{category}' 的竞品数据...")
    state["raw_data"] = get_competitor_data(category)
    return state


# 3. Analyst: structured analysis
analyst_prompt = ChatPromptTemplate.from_template("""
你是一位专业的电商竞品分析师。

用户问题: {query}
品类: {category}
竞品原始数据:
{raw_data}

请进行深度分析，输出以下结构：
1. 价格带分布（竞品定价策略）
2. 用户核心痛点（从差评提炼）
3. 功能差异化分析（各家的核心卖点）
4. 市场机会缺口（哪个价位/功能有空白）
5. 月销量对比（谁在赢得市场）

保持分析客观，数据驱动，不超过500字。
""")

def analyst_node(state: AnalysisState) -> AnalysisState:
    print("[Analyst] 正在分析竞品数据...")
    resp = analyst_prompt.invoke({
        "query": state["user_query"],
        "category": state["product_category"],
        "raw_data": json.dumps(state["raw_data"], ensure_ascii=False, indent=2),
    })
    # Use LLM for analysis
    result = (analyst_prompt | llm).invoke({
        "query": state["user_query"],
        "category": state["product_category"],
        "raw_data": json.dumps(state["raw_data"], ensure_ascii=False, indent=2),
    })
    state["analysis"] = result.content
    return state


# 4. Writer: format into clean report
writer_prompt = ChatPromptTemplate.from_template("""
你是一位专业的商业报告撰写专家。

基于以下分析内容，撰写一份简洁易读的竞品分析报告。

原始分析:
{analysis}

用户原始问题: {query}

要求：
- 开头一句话给出核心结论（BLUF 原则）
- 使用 Markdown 格式，结构清晰
- 末尾给出1-2条可执行的选品/定价建议
- 语气专业但易读，适合电商运营决策使用
""")

def writer_node(state: AnalysisState) -> AnalysisState:
    print("[Writer] 正在生成最终报告...")
    result = (writer_prompt | llm).invoke({
        "analysis": state["analysis"],
        "query": state["user_query"],
    })
    state["final_report"] = result.content
    return state


# 5. Chat fallback
def chat_node(state: AnalysisState) -> AnalysisState:
    state["final_report"] = (
        "您好！我是电商竞品分析助手。\n\n"
        "您可以问我：\n"
        "- 「帮我分析一下耳机市场的竞品」\n"
        "- 「保温杯头部玩家的定价策略是什么」\n"
        "- 「我想选一个竞争没那么激烈的品类」\n\n"
        "请告诉我您想分析的品类 👇"
    )
    return state


# ── Graph ─────────────────────────────────────────────────────────────────────

def route_after_router(state: AnalysisState) -> str:
    return state["intent"]


graph = StateGraph(AnalysisState)

graph.add_node("router",   router_node)
graph.add_node("crawler",  crawler_node)
graph.add_node("analyst",  analyst_node)
graph.add_node("writer",   writer_node)
graph.add_node("chat",     chat_node)

graph.add_edge(START, "router")
graph.add_conditional_edges(
    "router",
    route_after_router,
    {"analyze": "crawler", "chat": "chat"},
)
graph.add_edge("crawler", "analyst")
graph.add_edge("analyst",  "writer")
graph.add_edge("writer",   END)
graph.add_edge("chat",     END)

app = graph.compile()


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 55)
    print("  电商竞品分析 Agent  (输入 q 退出)")
    print("=" * 55)

    state: AnalysisState = {
        "user_query": "",
        "intent": "",
        "product_category": "",
        "raw_data": {},
        "analysis": "",
        "final_report": "",
        "chat_history": [],
    }

    while True:
        query = input("\n你: ").strip()
        if query.lower() in ("q", "exit", "quit"):
            print("再见！")
            break
        if not query:
            continue

        state["user_query"] = query
        result = app.invoke(state)
        state = result

        print(f"\n助手:\n{result['final_report']}")

        state["chat_history"].append(f"User: {query}")
        state["chat_history"].append(f"Agent: {result['final_report'][:200]}")


if __name__ == "__main__":
    main()
