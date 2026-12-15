FROM python:3.12-slim

WORKDIR /app

# 禁用 Python 缓冲，确保容器日志实时输出
ENV PYTHONUNBUFFERED=1

# 优先拷贝依赖清单，利用 Docker 分层缓存加速二次构建
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 拷贝核心源码、测试集与评测脚本
COPY src/ ./src/
COPY data/ ./data/
COPY scripts/ ./scripts/
COPY tests/ ./tests/

EXPOSE 8088

# 默认启动 FastAPI 对话与实时合规校验服务（运行容器时通过 --env-file .env 注入密钥）
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8088"]
