# LoRA微调模块使用指南

本项目集成了基于LoRA（Low-Rank Adaptation）的大模型微调功能，可以让你在简历上展示大模型算法相关的工作经验。

## 📋 目录

- [功能特点](#功能特点)
- [快速开始](#快速开始)
- [数据准备](#数据准备)
- [训练模型](#训练模型)
- [使用微调后的模型](#使用微调后的模型)
- [技术细节](#技术细节)
- [常见问题](#常见问题)

## ✨ 功能特点

- ✅ **参数高效**：使用LoRA技术，只需训练少量参数（通常<1%）
- ✅ **显存友好**：支持8bit量化，可在消费级GPU上训练
- ✅ **易于使用**：提供简单的命令行接口
- ✅ **模型兼容**：支持Qwen、ChatGLM、LLaMA等主流开源模型
- ✅ **即插即用**：训练后的模型可直接用于推理

## 🚀 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

主要依赖包括：
- `torch` - PyTorch深度学习框架
- `transformers` - HuggingFace Transformers库
- `peft` - 参数高效微调库
- `datasets` - 数据集处理库
- `accelerate` - 训练加速库
- `bitsandbytes` - 8bit量化支持（可选）

### 2. 准备数据

创建JSONL格式的训练数据，参考 `data/train_example.jsonl`：

```json
{"instruction": "什么是Transformer？", "input": "", "output": "Transformer是一种基于注意力机制的神经网络架构..."}
{"instruction": "解释一下注意力机制", "input": "", "output": "注意力机制允许模型动态关注输入序列的不同部分..."}
```

### 3. 开始训练

```bash
python train_lora.py \
    --model_name Qwen/Qwen2-1_8B-Chat \
    --data_path data/train_example.jsonl \
    --output_dir ./lora_output \
    --num_epochs 3 \
    --batch_size 4 \
    --learning_rate 2e-4
```

### 4. 使用微调后的模型

```bash
python inference_lora.py \
    --base_model Qwen/Qwen2-1_8B-Chat \
    --lora_model ./lora_output
```

## 📊 数据准备

### 数据格式

支持三种数据格式：

1. **标准格式**（推荐）：
```json
{"instruction": "问题", "input": "上下文", "output": "回答"}
```

2. **简化格式**：
```json
{"prompt": "问题", "response": "回答"}
```

3. **问答格式**：
```json
{"question": "问题", "answer": "回答"}
```

### 数据量建议

- **最少**：500-1000条样本
- **推荐**：2000-5000条样本
- **理想**：10000+条样本

### 针对文档问答任务

如果你的目标是微调用于文档问答，建议：

1. 从RAG系统中提取真实问答对
2. 包含多种文档类型和问题难度
3. 确保答案准确且与文档一致

## 🎯 训练模型

### 基本训练命令

```bash
python train_lora.py \
    --model_name <模型名称> \
    --data_path <训练数据路径> \
    --output_dir <输出目录>
```

### 常用参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--model_name` | 基础模型名称 | 必填 |
| `--data_path` | 训练数据路径 | 必填 |
| `--output_dir` | 输出目录 | `./lora_output` |
| `--num_epochs` | 训练轮数 | `3` |
| `--batch_size` | 批次大小 | `4` |
| `--learning_rate` | 学习率 | `2e-4` |
| `--lora_r` | LoRA rank | `8` |
| `--lora_alpha` | LoRA alpha | `16` |
| `--use_8bit` | 使用8bit量化 | `False` |

### 完整示例

```bash
# 使用8bit量化训练（节省显存）
python train_lora.py \
    --model_name Qwen/Qwen2-1_8B-Chat \
    --data_path data/train.jsonl \
    --eval_data_path data/eval.jsonl \
    --output_dir ./lora_output \
    --num_epochs 5 \
    --batch_size 2 \
    --gradient_accumulation_steps 8 \
    --learning_rate 2e-4 \
    --lora_r 16 \
    --lora_alpha 32 \
    --use_8bit \
    --fp16
```

### 支持的模型

- **Qwen系列**：`Qwen/Qwen2-1_8B-Chat`, `Qwen/Qwen2-7B-Chat` 等
- **ChatGLM系列**：`THUDM/chatglm3-6b` 等
- **LLaMA系列**：`meta-llama/Llama-2-7b-chat-hf` 等
- **Baichuan系列**：`baichuan-inc/Baichuan2-7B-Chat` 等

## 🔧 使用微调后的模型

### 方式1：使用推理脚本

```bash
python inference_lora.py \
    --base_model Qwen/Qwen2-1_8B-Chat \
    --lora_model ./lora_output
```

### 方式2：在代码中使用

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# 加载基础模型
base_model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2-1_8B-Chat")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2-1_8B-Chat")

# 加载LoRA权重
model = PeftModel.from_pretrained(base_model, "./lora_output")
model = model.merge_and_unload()  # 合并权重

# 使用模型进行推理
prompt = "Human: 什么是Transformer？\n\nAssistant: "
inputs = tokenizer(prompt, return_tensors="pt")
outputs = model.generate(**inputs, max_length=512)
response = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(response)
```

### 方式3：集成到现有项目

可以将微调后的模型集成到 `smart_agent_core/core/llm.py` 中，替换原有的API调用。

## 🔬 技术细节

### LoRA原理

LoRA（Low-Rank Adaptation）通过在预训练模型的权重矩阵旁添加低秩分解矩阵来实现微调：

```
ΔW = BA
```

其中：
- `B` 是 r×d 的矩阵
- `A` 是 d×r 的矩阵
- `r` 是rank参数（通常8-64）
- `d` 是原始权重矩阵的维度

### 关键参数

- **lora_r**：控制低秩矩阵的维度，越大模型容量越大但参数越多
- **lora_alpha**：缩放因子，通常设为r的2倍
- **lora_dropout**：防止过拟合的dropout率

### 显存优化

- 使用 `--use_8bit` 启用8bit量化，可节省约50%显存
- 调整 `--batch_size` 和 `--gradient_accumulation_steps` 平衡显存和训练速度
- 使用 `--fp16` 启用混合精度训练

## ❓ 常见问题

### Q1: 训练需要多少显存？

- **不使用量化**：7B模型约需要16GB显存
- **使用8bit量化**：7B模型约需要8GB显存
- **更小的模型**：1.8B模型约需要4-6GB显存

### Q2: 训练需要多长时间？

取决于数据量、模型大小和硬件：
- 1000条样本，1.8B模型：约30分钟-1小时
- 5000条样本，7B模型：约2-4小时

### Q3: 如何选择LoRA参数？

- **r=8, alpha=16**：适合大多数场景，参数少
- **r=16, alpha=32**：适合复杂任务，效果更好但参数更多
- **r=64, alpha=128**：适合大规模数据，接近全量微调效果

### Q4: 如何评估模型效果？

1. 使用验证集评估损失
2. 人工评估生成质量
3. 在特定任务上测试准确率

### Q5: 可以微调哪些层？

默认自动检测，通常包括：
- 注意力层的Q、K、V、O投影
- 前馈网络的gate、up、down投影

## 📝 简历亮点

完成LoRA微调后，你可以在简历中突出：

1. **大模型微调经验**：掌握LoRA等参数高效微调技术
2. **实践能力**：完成端到端的模型训练和部署流程
3. **技术深度**：理解注意力机制、低秩分解等核心算法
4. **工程能力**：能够处理数据准备、训练优化、模型推理等全流程

## 📚 参考资料

- [LoRA论文](https://arxiv.org/abs/2106.09685)
- [PEFT文档](https://huggingface.co/docs/peft)
- [Transformers文档](https://huggingface.co/docs/transformers)

## 🤝 贡献

欢迎提交Issue和Pull Request！

