# 智能文档问答助手 (Smart Doc Assistant)

一个基于Agent架构的智能文档问答系统，集成了RAG、记忆管理和LoRA微调功能。

## ✨ 主要功能

### 1. 智能文档问答
- 📄 支持PDF文档上传和处理
- 🔍 基于RAG的文档检索和问答
- 💾 多类型记忆管理（工作记忆、情景记忆、语义记忆）

### 2. Agent架构
- 🤖 基于Function Calling的自主智能体
- 🛠️ 工具链集成（RAG工具、记忆工具）
- 🧠 智能决策和规划能力

### 3. **LoRA大模型微调** ⭐
- 🎯 参数高效的LoRA微调技术
- 💻 支持8bit量化，显存友好
- 🔧 简单易用的训练接口
- 📊 完整的训练和推理流程

## 🚀 快速开始

### 环境配置

1. 克隆项目
```bash
git clone <repository-url>
cd smart-doc-assistant
```

2. 安装依赖
```bash
pip install -r requirements.txt
```

3. 配置环境变量
创建 `.env` 文件：
```env
LLM_API_KEY=your_api_key
LLM_MODEL_ID=your_model_id
LLM_BASE_URL=your_base_url
```

### 运行应用

```bash
python app_main.py
```

访问 http://localhost:7860 使用Web界面。

## 📚 LoRA微调功能

### 快速开始

1. **准备数据**
   数据格式参考 `data/train_example.jsonl`

2. **开始训练**
```bash
# Linux/Mac
bash quick_start_lora.sh

# Windows
quick_start_lora.bat

# 或直接使用Python
python train_lora.py \
    --model_name Qwen/Qwen2-1_8B-Chat \
    --data_path data/train_example.jsonl \
    --output_dir ./lora_output
```

3. **使用微调后的模型**
```bash
python inference_lora.py \
    --base_model Qwen/Qwen2-1_8B-Chat \
    --lora_model ./lora_output
```

详细文档请查看 [FINE_TUNING_README.md](FINE_TUNING_README.md)

## 📁 项目结构

```
smart-doc-assistant/
├── app_main.py                 # 主应用入口
├── train_lora.py              # LoRA训练脚本
├── inference_lora.py          # LoRA推理脚本
├── smart_agent_core/          # 核心模块
│   ├── core/                  # 核心组件（LLM、Agent等）
│   ├── agents/                # 各种Agent实现
│   ├── tools/                 # 工具链
│   ├── memory/                # 记忆管理
│   └── fine_tuning/           # LoRA微调模块 ⭐
│       ├── trainer.py         # LoRA训练器
│       └── data_processor.py  # 数据处理
├── data/                      # 数据目录
│   ├── train_example.jsonl   # 示例训练数据
│   └── README.md             # 数据说明
├── requirements.txt           # 依赖列表
└── FINE_TUNING_README.md      # 微调详细文档
```

## 🎯 核心特性

### Agent架构
- **FunctionCallAgent**: 基于函数调用的智能体
- **ReActAgent**: 推理-行动循环智能体
- **PlanSolveAgent**: 规划求解智能体
- **ReflectionAgent**: 反思型智能体

### 记忆系统
- **工作记忆**: 短期上下文记忆
- **情景记忆**: 事件和经历记忆
- **语义记忆**: 知识和概念记忆
- **感知记忆**: 多模态感知记忆

### RAG系统
- 文档分块和向量化
- Qdrant向量数据库
- 语义检索和重排序

### LoRA微调 ⭐
- 支持主流开源模型（Qwen、ChatGLM、LLaMA等）
- 自动检测目标模块
- 8bit量化支持
- 完整的训练和推理流程

## 💡 使用场景

1. **文档问答**: 上传技术文档，智能问答
2. **知识管理**: 记录学习笔记，建立知识库
3. **模型微调**: 针对特定领域微调大模型
4. **研究学习**: 理解Agent、RAG、LoRA等前沿技术

## 🔧 技术栈

- **框架**: Gradio, LangChain
- **LLM**: OpenAI API, 支持多种开源模型
- **向量数据库**: Qdrant
- **微调**: PEFT, Transformers
- **深度学习**: PyTorch

## 📝 简历亮点

完成本项目后，你可以在简历中突出：

1. ✅ **大模型微调经验**: 掌握LoRA等参数高效微调技术
2. ✅ **Agent开发能力**: 实现自主智能体系统
3. ✅ **RAG系统设计**: 构建完整的检索增强生成系统
4. ✅ **全栈AI开发**: 从数据处理到模型部署的完整流程

## 📖 文档

- [LoRA微调详细文档](FINE_TUNING_README.md)
- [数据准备说明](data/README.md)

## 🤝 贡献

欢迎提交Issue和Pull Request！

## 📄 许可证

MIT License

