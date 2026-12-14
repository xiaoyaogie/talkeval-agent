"""标准 MCP 协议端到端验收脚本（真实拉起 MCP Server -> list_tools -> call_tool）。"""

import asyncio
import json
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

PROJECT_ROOT = Path(__file__).resolve().parent.parent


async def run_mcp_eval() -> None:
    """通过官方 stdio 客户端连接本项目的 MCP Server，验证工具发现与真实调用。"""
    server_params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "src.mcp_server"],
        cwd=str(PROJECT_ROOT),
    )

    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            # 1. MCP 握手初始化
            await session.initialize()

            # 2. 自动发现 Server 暴露的所有标准工具
            tools_resp = await session.list_tools()
            tool_names = []
            print("========== 一、MCP 工具自动发现（list_tools） ==========")
            for tool in tools_resp.tools:
                tool_names.append(tool.name)
                print(f"- {tool.name}: {tool.description}")
            print("工具发现校验:", "PASS" if len(tool_names) == 3 else "FAIL")

            # 3. 通过 MCP 协议真实调用混合 RAG 检索工具
            print("\n========== 二、MCP 调用混合 RAG 检索工具 ==========")
            rag_call = await session.call_tool(
                "search_financial_faq",
                arguments={"query": "手头宽裕了，想把欠的钱一次性还掉要收违约金吗？", "top_k": 2},
            )
            rag_data = json.loads(rag_call.content[0].text)
            hit_ids = [h["id"] for h in rag_data["hits"]]
            print("命中知识 ID:", hit_ids, "| 说明:", rag_data["reason"])
            print("RAG 工具校验:", "PASS" if "FAQ-006" in hit_ids else "FAIL")

            # 4. 通过 MCP 协议真实调用合规质检工具（验证能抓住违规承诺）
            print("\n========== 三、MCP 调用金融合规质检工具 ==========")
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
