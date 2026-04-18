# Ecom Competitor Agent | 电商竞品分析 Agent

A multi-agent system for e-commerce competitive analysis, built with LangGraph.  
基于 LangGraph 构建的电商竞品分析多智能体系统。

## Architecture | 架构

```
User Query
    |
[Router] — intent detection
    |
    ├── "analyze" → [Crawler] → [Analyst] → [Writer] → Report
    |
    └── "chat"   → [Chat] → Guidance
```

| Agent | Role |
|---|---|
| **Router** | Intent classification — analysis vs. general chat |
| **Crawler** | Fetch competitor data (price, ratings, reviews, sales) |
| **Analyst** | Structured analysis: pricing gaps, user pain points, market opportunities |
| **Writer** | Format into a clean, actionable business report |

## Quick Start

```bash
# 1. Clone and install
git clone https://github.com/G3-58/ecom-competitor-agent.git
cd ecom-competitor-agent
pip install -r requirements.txt

# 2. Configure API key
cp .env.example .env
# Edit .env and add your DASHSCOPE_API_KEY

# 3. Run
python main.py
```

## Example Output

```
你: 帮我分析一下耳机市场的竞品

[Crawler] 正在获取 '耳机' 的竞品数据...
[Analyst] 正在分析竞品数据...
[Writer]  正在生成最终报告...

助手:
## 耳机市场竞品分析报告

**核心结论**：中高端降噪耳机市场由索尼垄断，苹果占据溢价区间，
800-1500元价位存在明显空白，性价比市场安克强势。

### 价格带分布
- 高端（3000+）：AirPods Max ¥4399
- 中高端（2000-3000）：索尼 WH-1000XM5 ¥2499  ← 月销8000台
- 性价比（300-500）：安克 Q45 ¥399  ← 月销20000台
...
```

## Key Design Patterns | 核心设计模式

- **Conditional Routing**: Intent-based agent dispatch
- **Sequential Pipeline**: Crawler → Analyst → Writer with state passing
- **Conversation Memory**: `chat_history` across turns
- **Structured Output**: LLM returns JSON for routing decisions

## Customization

Replace `MOCK_COMPETITOR_DB` in `main.py` with real data sources:
- JD / Taobao open API
- Web crawling (BeautifulSoup / Playwright)
- Third-party e-commerce data services

## Tech Stack

- **LangGraph** — multi-agent workflow orchestration
- **LangChain** — LLM abstraction and prompt management
- **Qwen (通义千问)** — underlying LLM

---

*Part of my LLM / Agent project portfolio. See also: [llm-agent-playground](https://github.com/G3-58/llm-agent-playground)*
