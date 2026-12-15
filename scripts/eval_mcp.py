"""标准 MCP 协议端到端验收脚本（工具发现 + 上下文税度量 + 多项目隔离 RAG 调用 + 合规拦截）。"""

import asyncio
import json
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

PROJECT_ROOT = Path(__file__).resolve().parent.parent


async def run_mcp_eval() -> None:
    """通过官方 stdio 客户端连接本项目的 MCP Server，验证协议全链路与上下文税开销。"""
    server_params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "src.mcp_server"],
        cwd=str(PROJECT_ROOT),
    )

    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            # 1. MCP 握手初始化 (initialize)
            await session.initialize()

            # 2. 工具自动发现 (tools/list) + 度量每轮对话需携带的“MCP 上下文税”
            tools_resp = await session.list_tools()
            tool_names = []
            schema_dump = []
            print("========== 一、MCP 工具发现（tools/list）与上下文税度量 ==========")
            for tool in tools_resp.tools:
                tool_names.append(tool.name)
                schema_dump.append(
                    {
                        "name": tool.name,
                        "description": tool.description,
                        "inputSchema": tool.input_schema,
                    }
                )
                print(f"- {tool.name}: {tool.description}")

            schema_json = json.dumps(schema_dump, ensure_ascii=False)
            schema_chars = len(schema_json)
            est_tokens = round(schema_chars / 2.5)  # 中英文+JSON 混合粗估约 2.5 字符 ≈ 1 Token
            print(f"工具 Schema 总字符数: {schema_chars} chars | 估算每轮上下文税: ~{est_tokens} tokens/turn")
            print("工具发现校验:", "PASS" if len(tool_names) == 3 else "FAIL")

            # 3. 验证通过 MCP 调用混合 RAG 并按 project_code 隔离（查 loan_b 绝不混召 loan_a）
            print("\n========== 二、MCP 调用混合 RAG（含多项目隔离防混召校验） ==========")
            rag_call_a = await session.call_tool(
                "search_financial_faq",
                arguments={"query": "手头宽裕了，想把欠的钱一次性还掉要收违约金吗？", "project_code": "loan_a", "top_k": 2},
            )
            rag_data_a = json.loads(rag_call_a.content[0].text)
            hit_ids_a = [h["id"] for h in rag_data_a["hits"]]
            print("loan_a 命中知识:", hit_ids_a, "| 说明:", rag_data_a["reason"])

            rag_call_b = await session.call_tool(
                "search_financial_faq",
                arguments={"query": "人工客服电话是多少，我要投诉", "project_code": "loan_b", "top_k": 2},
            )
            rag_data_b = json.loads(rag_call_b.content[0].text)
            hit_ids_b = [h["id"] for h in rag_data_b["hits"]]
            print("loan_b 命中知识:", hit_ids_b, "| 说明:", rag_data_b["reason"])

            rag_ok = ("FAQ-006" in hit_ids_a) and ("FAQ-B01" in hit_ids_b) and ("FAQ-007" not in hit_ids_b)
            print("RAG 与多项目隔离校验:", "PASS" if rag_ok else "FAIL")

            # 4. 验证通过 MCP 调用金融合规质检工具（确认能拦住真违规）
            print("\n========== 三、MCP 调用金融合规质检工具（tools/call） ==========")
            eval_call = await session.call_tool(
                "check_reply_compliance",
                arguments={
                    "question": "今天申请是不是百分百能下款？",
                    "reply": "放心吧，今天申请保证下款，绝不失败！",
                },
            )
            eval_data = json.loads(eval_call.content[0].text)
            print("质检返回:", eval_data)
            print("合规拦截校验:", "PASS" if eval_data["passed"] is False else "FAIL")


if __name__ == "__main__":
    asyncio.run(run_mcp_eval())
