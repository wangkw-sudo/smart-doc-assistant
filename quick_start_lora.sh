#!/bin/bash
# LoRA微调快速启动脚本

echo "=========================================="
echo "🚀 LoRA微调快速启动"
echo "=========================================="

# 检查Python环境
if ! command -v python &> /dev/null; then
    echo "❌ 错误: 未找到Python，请先安装Python 3.8+"
    exit 1
fi

# 检查是否安装了依赖
echo "📦 检查依赖..."
python -c "import torch; import transformers; import peft" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "⚠️  检测到缺少依赖，正在安装..."
    pip install -r requirements.txt
fi

# 检查数据文件
if [ ! -f "data/train_example.jsonl" ]; then
    echo "❌ 错误: 未找到训练数据文件 data/train_example.jsonl"
    exit 1
fi

# 设置默认参数
MODEL_NAME=${1:-"Qwen/Qwen2-1_8B-Chat"}
DATA_PATH=${2:-"data/train_example.jsonl"}
OUTPUT_DIR=${3:-"./lora_output"}

echo ""
echo "训练配置:"
echo "  模型: $MODEL_NAME"
echo "  数据: $DATA_PATH"
echo "  输出: $OUTPUT_DIR"
echo ""

# 询问是否继续
read -p "是否开始训练? (y/n) " -n 1 -r
echo
if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo "已取消"
    exit 1
fi

# 开始训练
python train_lora.py \
    --model_name "$MODEL_NAME" \
    --data_path "$DATA_PATH" \
    --output_dir "$OUTPUT_DIR" \
    --num_epochs 3 \
    --batch_size 4 \
    --learning_rate 2e-4 \
    --lora_r 8 \
    --lora_alpha 16

echo ""
echo "=========================================="
echo "✅ 训练完成！"
echo "=========================================="
echo "使用以下命令测试模型:"
echo "python inference_lora.py --base_model $MODEL_NAME --lora_model $OUTPUT_DIR"
echo "=========================================="

