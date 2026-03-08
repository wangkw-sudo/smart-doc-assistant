#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LoRA模型推理脚本

使用方法:
    python inference_lora.py --base_model Qwen/Qwen2-1_8B-Chat --lora_model ./lora_output
"""

import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel


def main():
    parser = argparse.ArgumentParser(description="LoRA模型推理脚本")
    parser.add_argument("--base_model", type=str, required=True,
                       help="基础模型名称或路径")
    parser.add_argument("--lora_model", type=str, required=True,
                       help="LoRA模型路径")
    parser.add_argument("--max_length", type=int, default=512,
                       help="最大生成长度")
    parser.add_argument("--temperature", type=float, default=0.7,
                       help="温度参数")
    parser.add_argument("--top_p", type=float, default=0.9,
                       help="top_p参数")
    
    args = parser.parse_args()
    
    print("📥 加载基础模型...")
    tokenizer = AutoTokenizer.from_pretrained(
        args.base_model,
        trust_remote_code=True
    )
    
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        trust_remote_code=True,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto"
    )
    
    print("📥 加载LoRA权重...")
    model = PeftModel.from_pretrained(base_model, args.lora_model)
    model = model.merge_and_unload()  # 合并LoRA权重到基础模型
    
    print("✅ 模型加载完成！\n")
    
    # 交互式对话
    print("=" * 60)
    print("开始对话（输入 'quit' 或 'exit' 退出）")
    print("=" * 60)
    
    while True:
        user_input = input("\n用户: ").strip()
        
        if user_input.lower() in ['quit', 'exit', '退出']:
            print("再见！")
            break
        
        if not user_input:
            continue
        
        # 构建输入
        prompt = f"Human: {user_input}\n\nAssistant: "
        inputs = tokenizer(prompt, return_tensors="pt")
        
        if torch.cuda.is_available():
            inputs = {k: v.cuda() for k, v in inputs.items()}
        
        # 生成回答
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_length=args.max_length,
                temperature=args.temperature,
                top_p=args.top_p,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id
            )
        
        # 解码输出
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # 提取助手回复部分
        if "Assistant:" in response:
            response = response.split("Assistant:")[-1].strip()
        else:
            response = response[len(prompt):].strip()
        
        print(f"助手: {response}")


if __name__ == "__main__":
    main()

