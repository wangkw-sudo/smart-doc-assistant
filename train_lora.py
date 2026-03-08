#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LoRA微调训练脚本

使用方法:
    python train_lora.py --model_name Qwen/Qwen2-1_8B-Chat --data_path data/train.jsonl

示例:
    python train_lora.py \
        --model_name Qwen/Qwen2-1_8B-Chat \
        --data_path data/train.jsonl \
        --output_dir ./lora_output \
        --num_epochs 3 \
        --batch_size 4 \
        --learning_rate 2e-4
"""

import argparse
import os
from smart_agent_core.fine_tuning import LoRATrainer, DataProcessor


def main():
    parser = argparse.ArgumentParser(description="LoRA微调训练脚本")
    
    # 模型参数
    parser.add_argument("--model_name", type=str, required=True,
                       help="基础模型名称或路径，例如: Qwen/Qwen2-1_8B-Chat")
    parser.add_argument("--output_dir", type=str, default="./lora_output",
                       help="输出目录，默认为 ./lora_output")
    
    # 数据参数
    parser.add_argument("--data_path", type=str, required=True,
                       help="训练数据路径（JSONL格式）")
    parser.add_argument("--eval_data_path", type=str, default=None,
                       help="验证数据路径（可选）")
    parser.add_argument("--format_type", type=str, default="general",
                       choices=["general", "qwen", "chatglm"],
                       help="数据格式类型")
    parser.add_argument("--max_length", type=int, default=512,
                       help="最大序列长度")
    
    # LoRA参数
    parser.add_argument("--lora_r", type=int, default=8,
                       help="LoRA rank参数，默认为8")
    parser.add_argument("--lora_alpha", type=int, default=16,
                       help="LoRA alpha参数，默认为16")
    parser.add_argument("--lora_dropout", type=float, default=0.05,
                       help="LoRA dropout率，默认为0.05")
    parser.add_argument("--use_8bit", action="store_true",
                       help="是否使用8bit量化（节省显存）")
    
    # 训练参数
    parser.add_argument("--num_epochs", type=int, default=3,
                       help="训练轮数，默认为3")
    parser.add_argument("--batch_size", type=int, default=4,
                       help="批次大小，默认为4")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4,
                       help="梯度累积步数，默认为4")
    parser.add_argument("--learning_rate", type=float, default=2e-4,
                       help="学习率，默认为2e-4")
    parser.add_argument("--warmup_steps", type=int, default=100,
                       help="预热步数，默认为100")
    parser.add_argument("--save_steps", type=int, default=500,
                       help="保存检查点步数，默认为500")
    parser.add_argument("--logging_steps", type=int, default=10,
                       help="日志记录步数，默认为10")
    parser.add_argument("--fp16", action="store_true", default=True,
                       help="是否使用混合精度训练")
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("🚀 LoRA微调训练")
    print("=" * 60)
    print(f"模型: {args.model_name}")
    print(f"数据: {args.data_path}")
    print(f"输出: {args.output_dir}")
    print("=" * 60)
    
    # 检查数据文件
    if not os.path.exists(args.data_path):
        raise FileNotFoundError(f"训练数据文件不存在: {args.data_path}")
    
    if args.eval_data_path and not os.path.exists(args.eval_data_path):
        raise FileNotFoundError(f"验证数据文件不存在: {args.eval_data_path}")
    
    # 初始化训练器
    trainer = LoRATrainer(
        model_name_or_path=args.model_name,
        output_dir=args.output_dir,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        use_8bit=args.use_8bit
    )
    
    # 初始化数据处理器
    data_processor = DataProcessor(
        tokenizer=trainer.tokenizer,
        max_length=args.max_length
    )
    
    # 准备训练数据
    print("\n📊 准备训练数据...")
    train_dataset = data_processor.create_dataset(
        data_path=args.data_path,
        format_type=args.format_type
    )
    print(f"✅ 训练样本数: {len(train_dataset)}")
    
    # 准备验证数据（如果有）
    eval_dataset = None
    if args.eval_data_path:
        print("\n📊 准备验证数据...")
        eval_dataset = data_processor.create_dataset(
            data_path=args.eval_data_path,
            format_type=args.format_type
        )
        print(f"✅ 验证样本数: {len(eval_dataset)}")
    
    # 开始训练
    print("\n" + "=" * 60)
    trainer.train(
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        num_epochs=args.num_epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        fp16=args.fp16
    )
    
    print("\n" + "=" * 60)
    print("🎉 训练完成！")
    print(f"模型已保存到: {args.output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()

