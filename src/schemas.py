"""FastAPI 接口请求与响应 Pydantic 数据模型。"""

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """对话接口请求参数模型。"""

    question: str = Field(..., min_length=1, max_length=500, description="用户提问内容，不能为空")
    user_id: str | None = Field(None, min_length=1, max_length=64, description="用户唯一标识（传入后启用跨会话长期记忆）")
    project_code: str = Field("loan_a", min_length=1, max_length=32, description="业务项目编码，用于知识库多项目隔离防混召")
    temperature: float = Field(0.2, ge=0.0, le=1.0, description="大模型采样温度，范围 0.0~1.0")
    use_rag: bool = Field(True, description="是否开启混合 RAG 知识检索（默认开启）")


class RagTrace(BaseModel):
    """混合 RAG 检索过程追踪信息。"""

    enabled: bool = Field(..., description="本次请求是否启用了 RAG")
    project_code: str = Field(..., description="本次检索限定的项目编码")
    skipped: bool = Field(..., description="是否被闲聊门控跳过检索")
    reason: str = Field(..., description="门控或检索说明")
    hit_ids: list[str] = Field(default_factory=list, description="命中的知识库 FAQ ID 列表")
    hit_topics: list[str] = Field(default_factory=list, description="命中的知识主题列表")


class MemoryTrace(BaseModel):
    """长期记忆读写过程追踪信息。"""

    enabled: bool = Field(..., description="本次请求是否启用了长期记忆")
    loaded: dict[str, str] = Field(default_factory=dict, description="本轮对话前加载的历史记忆")
    updated: dict[str, str] = Field(default_factory=dict, description="本轮新抽取并更新落库的记忆")


class ComplianceResult(BaseModel):
    """两层合规校验结果模型。"""

    passed: bool = Field(..., description="是否通过合规校验")
    stage: str = Field(..., description="判定阶段：rule_pass / llm_judge_pass / llm_judge_fail")
    hit_words: list[str] = Field(default_factory=list, description="规则初筛命中的敏感词列表")
    reason: str = Field(..., description="判定说明或裁判理由")


class ChatResponse(BaseModel):
    """对话接口响应模型。"""

    question: str = Field(..., description="原始用户提问")
    reply: str = Field(..., description="模型最终回复")
    latency_ms: float = Field(..., description="大模型接口响应耗时（毫秒）")
    model: str = Field(..., description="实际调用的模型名称")
    rag: RagTrace = Field(..., description="混合 RAG 检索追踪结果")
    memory: MemoryTrace = Field(..., description="跨会话长期记忆追踪结果")
    compliance: ComplianceResult = Field(..., description="实时合规校验结果")
