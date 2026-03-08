"""
Smart Doc Assistant Core - 核心智能体框架 
"""

# 1. 核心组件 (确认文件存在后保留)
from .core.llm import HelloAgentsLLM
from .core.exceptions import HelloAgentsException

# 注意：下面这两个类如果你还没补全文件 (core/config.py, core/message.py)，
# 运行时会报错。建议尽快补全这两个文件。
try:
    from .core.config import Config
    from .core.message import Message
except ImportError:
    pass # 暂时忽略，避免启动直接崩溃

# 2. Agent 实现 (确认文件在 agents/ 目录下)
from .agents.simple_agent import SimpleAgent
from .agents.function_call_agent import FunctionCallAgent
from .agents.react_agent import ReActAgent
from .agents.tool_aware_agent import ToolAwareSimpleAgent

# 3. 工具系统 (保留注册机制)
from .tools.registry import ToolRegistry

# 4. 你的自定义工具 (这是最重要的！原文件里没有)
from .tools.builtin.rag_tool import RAGTool
from .tools.builtin.memory_tool import MemoryTool

__all__ = [
    # 核心
    "HelloAgentsLLM",
    "HelloAgentsException",
    "Config",
    "Message",

    # Agents
    "SimpleAgent",
    "FunctionCallAgent",
    "ReActAgent",
    "ToolAwareSimpleAgent",

    # Tools
    "ToolRegistry",
    "RAGTool",    # 👈 加上这个
    "MemoryTool"  # 👈 加上这个
]