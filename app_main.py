#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
智能文档问答助手 (Agent版) - 基于 HelloAgents 与 Function Calling

这是一个真正的自主智能体应用。
- 核心逻辑不再是 if-else，而是由 FunctionCallAgent 大脑自动规划。
- 支持由 LLM 决定何时检索文档(RAG)、何时记录笔记(Memory)、何时回顾历史。
"""

import os
import time
import json
from datetime import datetime
from typing import Dict, List, Optional, Any, Tuple
import gradio as gr

# 加载环境变量
from dotenv import load_dotenv
load_dotenv()

# === 核心组件导入 ===
# 确保你的项目结构已按建议调整，且 smart_agent_core 包在路径中
from smart_agent_core.core.llm import HelloAgentsLLM
from smart_agent_core.agents.function_call_agent import FunctionCallAgent
from smart_agent_core.tools.builtin.rag_tool import RAGTool
from smart_agent_core.tools.builtin.memory_tool import MemoryTool


class PDFLearningAgentApp:
    """基于 Agent 的智能文档学习助手"""

    def __init__(self, user_id: str = "default_user"):
        """初始化 Agent 及其工具链"""
        self.user_id = user_id
        self.session_id = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        # 1. 初始化大脑 (LLM)
        # 建议在 .env 中配置好 LLM_MODEL_ID, LLM_API_KEY 等
        self.llm = HelloAgentsLLM()

        # 2. 初始化手脚 (Tools)
        # RAG 工具：负责文档知识
        self.rag_tool = RAGTool(
            rag_namespace=f"pdf_{user_id}",
            collection_name="pdf_rag_store"
        )
        # Memory 工具：负责用户记忆 (笔记、历史、偏好)
        self.memory_tool = MemoryTool(
            user_id=user_id,
            memory_types=["working", "episodic", "semantic"] # 启用多种记忆类型
        )

        # 3. 组装 Autonomous Agent (注入灵魂)
        system_prompt = (
            "你是一个专业的智能文档学习助手。你的目标是帮助用户高效地阅读、理解和记忆文档内容。\n"
            "你有两个强大的工具：\n"
            "1. rag (知识库)：用于查阅、检索用户上传的文档内容。当用户问及文档细节时，请务必使用此工具。\n"
            "2. memory (记忆库)：用于记录用户的学习笔记、重点摘要，或回顾之前的学习内容。当用户说'记下来'或'我之前学了什么'时，使用此工具。\n"
            "请根据用户的意图，自主决定使用哪个工具，或者组合使用它们。\n"
            "回答要简洁、专业，并引用工具返回的信息。"
        )

        self.agent = FunctionCallAgent(
            name="DocLearningAgent",
            llm=self.llm,
            system_prompt=system_prompt,
            enable_tool_calling=True
        )

        # 4. 装备工具
        self.agent.add_tool(self.rag_tool)
        self.agent.add_tool(self.memory_tool)

        # 统计数据 (用于前端展示)
        self.stats = {
            "session_start": datetime.now(),
            "documents_loaded": 0,
            "interactions": 0
        }
        self.current_document = None

    def load_document(self, pdf_path: str) -> Dict[str, Any]:
        """
        [UI 动作] 加载文档
        注意：虽然 Agent 有 add_document 工具，但文件上传通常由 UI 明确触发。
        这里我们直接调用 rag_tool 来确保文件被立即处理，同时通知 Agent (可选)。
        """
        if not os.path.exists(pdf_path):
            return {"success": False, "message": f"文件不存在: {pdf_path}"}

        start_time = time.time()
        try:
            # 直接调用工具进行处理
            result_str = self.rag_tool.run({
                "action": "add_document",
                "file_path": pdf_path,
                "chunk_size": 1000,
                "chunk_overlap": 200
            })

            process_time = time.time() - start_time
            self.current_document = os.path.basename(pdf_path)
            self.stats["documents_loaded"] += 1

            # 可选：手动给 Agent 植入一条“刚读了一本书”的情景记忆，让它知道上下文
            self.memory_tool.run({
                "action": "add",
                "content": f"用户上传并加载了新文档：《{self.current_document}》",
                "memory_type": "episodic",
                "importance": 1.0
            })

            return {
                "success": True,
                "message": f"文档加载完成！(耗时: {process_time:.1f}秒)\n工具反馈: {result_str}",
                "document": self.current_document
            }
        except Exception as e:
            return {"success": False, "message": f"加载失败: {str(e)}"}

    def run_agent(self, user_input: str) -> str:
        """
        [核心逻辑] 运行 Agent
        此处不再有 if-else，全权交给 Agent.run()
        """
        if not user_input.strip():
            return ""
        
        self.stats["interactions"] += 1
        
        # === 见证奇迹的时刻 ===
        # Agent 会自动思考 -> 选工具 -> 执行 -> 再思考 -> 回答
        try:
            response = self.agent.run(user_input)
            return response
        except Exception as e:
            return f"❌ Agent 运行出错: {str(e)}\n请检查 LLM 配置或工具状态。"

    def get_stats(self) -> Dict[str, Any]:
        """获取统计"""
        duration = (datetime.now() - self.stats["session_start"]).total_seconds()
        # 获取底层工具的真实统计
        rag_stats = self.rag_tool.run({"action": "stats"})
        mem_stats = self.memory_tool.run({"action": "stats"})
        
        return {
            "会话时长": f"{duration:.0f}秒",
            "交互次数": self.stats["interactions"],
            "当前文档": self.current_document or "无",
            "RAG状态": "正常" if "正常" in rag_stats else "未初始化",
            "Memory状态": "正常"
        }


def create_gradio_ui():
    """创建 Gradio 界面"""
    # 全局实例容器
    state = {"app": None}

    def init_app(user_id):
        if not user_id: user_id = "web_user"
        state["app"] = PDFLearningAgentApp(user_id=user_id)
        return f"✅ Agent 已激活 (用户: {user_id})"

    def process_file(file_obj):
        if not state["app"]: return "❌ 请先初始化 Agent"
        if not file_obj: return "❌ 请上传文件"
        
        res = state["app"].load_document(file_obj.name)
        if res["success"]:
            return f"✅ {res['message']}"
        else:
            return f"❌ {res['message']}"

    def chat_function(message, history):
        """聊天处理函数"""
        if not state["app"]:
            return "", history + [[message, "❌ 请先点击上方的 [初始化 Agent] 按钮"]]
        
        # 调用 Agent
        response = state["app"].run_agent(message)
        
        history.append([message, response])
        return "", history

    def get_dashboard_stats():
        if not state["app"]: return "⚠️ Agent 未启动"
        s = state["app"].get_stats()
        return "\n".join([f"- **{k}**: {v}" for k,v in s.items()])

    # === UI 布局 ===
    with gr.Blocks(title="智能 Agent 文档助手", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# 🤖 智能文档 Agent (Powered by Function Calling)")
        gr.Markdown("这是一个真正的自主智能体。尝试对它说：**“帮我总结刚才上传的文档”** 或 **“把Transformer的定义记到笔记里”**。")

        with gr.Row():
            user_input = gr.Textbox(label="用户ID", value="admin", scale=3)
            init_btn = gr.Button("🚀 初始化 Agent", variant="primary", scale=1)
            status_output = gr.Textbox(label="状态", interactive=False, scale=2)
        
        init_btn.click(init_app, inputs=user_input, outputs=status_output)

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### 📂 知识库管理")
                file_upload = gr.File(label="上传 PDF 文档", file_types=[".pdf"])
                upload_log = gr.Textbox(label="上传日志", lines=3)
                file_upload.change(process_file, inputs=file_upload, outputs=upload_log)
                
                gr.Markdown("### 📊 实时状态")
                stats_box = gr.Markdown("等待数据...")
                refresh_btn = gr.Button("刷新统计")
                refresh_btn.click(get_dashboard_stats, outputs=stats_box)

            with gr.Column(scale=2):
                gr.Markdown("### 💬 Agent 对话")
                chatbot = gr.Chatbot(height=600, label="交互区域")
                msg = gr.Textbox(label="输入你的指令...", placeholder="例如：查找关于注意力机制的内容，并总结要点。")
                send = gr.Button("发送", variant="primary")
                
                msg.submit(chat_function, [msg, chatbot], [msg, chatbot])
                send.click(chat_function, [msg, chatbot], [msg, chatbot])

    return demo

def main():
    # 环境变量检查建议
    if not os.getenv("LLM_API_KEY"):
        print("⚠️ 警告: 未检测到 LLM_API_KEY，Agent 可能无法工作。请在 .env 文件中配置。")
    
    demo = create_gradio_ui()
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)

if __name__ == "__main__":
    main()