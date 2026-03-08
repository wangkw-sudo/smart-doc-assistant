"""数据处理模块 - 用于准备LoRA微调的训练数据"""

import json
import os
from typing import List, Dict, Any, Optional
from datasets import Dataset
from transformers import PreTrainedTokenizer


class DataProcessor:
    """处理训练数据，转换为模型训练所需的格式"""
    
    def __init__(self, tokenizer: PreTrainedTokenizer, max_length: int = 512):
        """
        初始化数据处理器
        
        Args:
            tokenizer: 分词器
            max_length: 最大序列长度
        """
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def load_jsonl(self, file_path: str) -> List[Dict[str, Any]]:
        """
        从JSONL文件加载数据
        
        格式示例:
        {"instruction": "问题", "input": "上下文", "output": "回答"}
        或
        {"prompt": "问题", "response": "回答"}
        """
        data = []
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    data.append(json.loads(line))
        return data
    
    def format_conversation(self, instruction: str, input_text: str = "", output: str = "") -> str:
        """
        格式化对话数据为模型训练格式
        
        支持多种格式：
        1. Qwen格式: <|im_start|>user\n{instruction}<|im_end|>\n<|im_start|>assistant\n{output}<|im_end|>
        2. ChatGLM格式: [Round 1]\n\n问：{instruction}\n\n答：{output}
        3. 通用格式: Human: {instruction}\n\nAssistant: {output}
        """
        # 使用通用格式，兼容大多数模型
        if input_text:
            prompt = f"Human: {instruction}\n\nContext: {input_text}\n\nAssistant: {output}"
        else:
            prompt = f"Human: {instruction}\n\nAssistant: {output}"
        return prompt
    
    def format_qwen(self, instruction: str, input_text: str = "", output: str = "") -> str:
        """Qwen模型专用格式"""
        if input_text:
            text = f"<|im_start|>user\n{instruction}\nContext: {input_text}<|im_end|>\n<|im_start|>assistant\n{output}<|im_end|>"
        else:
            text = f"<|im_start|>user\n{instruction}<|im_end|>\n<|im_start|>assistant\n{output}<|im_end|>"
        return text
    
    def process_data(self, data: List[Dict[str, Any]], format_type: str = "general") -> List[Dict[str, str]]:
        """
        处理原始数据为训练格式
        
        Args:
            data: 原始数据列表
            format_type: 格式类型 ("general", "qwen", "chatglm")
        
        Returns:
            处理后的数据列表
        """
        processed = []
        
        for item in data:
            # 支持多种输入格式
            instruction = item.get("instruction", item.get("prompt", item.get("question", "")))
            input_text = item.get("input", item.get("context", ""))
            output = item.get("output", item.get("response", item.get("answer", "")))
            
            if not instruction or not output:
                continue
            
            # 根据格式类型选择格式化方法
            if format_type == "qwen":
                text = self.format_qwen(instruction, input_text, output)
            else:
                text = self.format_conversation(instruction, input_text, output)
            
            processed.append({"text": text})
        
        return processed
    
    def tokenize_data(self, examples: Dict[str, List[str]]) -> Dict[str, List]:
        """
        对数据进行分词和编码
        
        Args:
            examples: 包含"text"字段的字典
        
        Returns:
            编码后的数据
        """
        # 对文本进行分词和编码
        tokenized = self.tokenizer(
            examples["text"],
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors=None
        )
        
        # 对于因果语言模型，labels就是input_ids
        tokenized["labels"] = tokenized["input_ids"].copy()
        
        return tokenized
    
    def create_dataset(self, data_path: str, format_type: str = "general") -> Dataset:
        """
        创建训练数据集
        
        Args:
            data_path: 数据文件路径（JSONL格式）
            format_type: 数据格式类型
        
        Returns:
            HuggingFace Dataset对象
        """
        # 加载数据
        raw_data = self.load_jsonl(data_path)
        
        # 处理数据
        processed_data = self.process_data(raw_data, format_type)
        
        # 创建Dataset
        dataset = Dataset.from_list(processed_data)
        
        # 分词和编码
        dataset = dataset.map(
            self.tokenize_data,
            batched=True,
            remove_columns=dataset.column_names
        )
        
        return dataset
    
    def save_processed_data(self, data: List[Dict[str, Any]], output_path: str):
        """保存处理后的数据"""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            for item in data:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')

