"""LoRA训练器 - 实现大模型的LoRA微调"""

import os
import torch
from typing import Optional, Dict, Any
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    TaskType
)
from datasets import Dataset


class LoRATrainer:
    """LoRA微调训练器"""
    
    def __init__(
        self,
        model_name_or_path: str,
        output_dir: str = "./lora_model",
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
        target_modules: Optional[list] = None,
        use_8bit: bool = False,
        device_map: str = "auto"
    ):
        """
        初始化LoRA训练器
        
        Args:
            model_name_or_path: 基础模型路径或名称
            output_dir: 输出目录
            lora_r: LoRA的rank参数
            lora_alpha: LoRA的alpha参数
            lora_dropout: LoRA的dropout率
            target_modules: 目标模块列表，如果为None则自动检测
            use_8bit: 是否使用8bit量化
            device_map: 设备映射
        """
        self.model_name_or_path = model_name_or_path
        self.output_dir = output_dir
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.target_modules = target_modules
        self.use_8bit = use_8bit
        self.device_map = device_map
        
        # 初始化模型和分词器
        self.tokenizer = None
        self.model = None
        self._load_model_and_tokenizer()
    
    def _load_model_and_tokenizer(self):
        """加载模型和分词器"""
        print(f"📥 正在加载模型: {self.model_name_or_path}")
        
        # 加载分词器
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name_or_path,
            trust_remote_code=True
        )
        
        # 设置pad_token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        
        # 加载模型
        model_kwargs = {
            "trust_remote_code": True,
            "device_map": self.device_map,
            "torch_dtype": torch.float16 if torch.cuda.is_available() else torch.float32
        }
        
        if self.use_8bit:
            from transformers import BitsAndBytesConfig
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_8bit=True
            )
        
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name_or_path,
            **model_kwargs
        )
        
        # 如果使用8bit，需要准备模型
        if self.use_8bit:
            self.model = prepare_model_for_kbit_training(self.model)
        
        print("✅ 模型加载完成")
    
    def _get_target_modules(self) -> list:
        """自动检测目标模块"""
        if self.target_modules:
            return self.target_modules
        
        # 根据模型类型自动选择目标模块
        model_name_lower = self.model_name_or_path.lower()
        
        if "qwen" in model_name_lower:
            return ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        elif "chatglm" in model_name_lower or "glm" in model_name_lower:
            return ["query_key_value", "dense", "dense_h_to_4h", "dense_4h_to_h"]
        elif "llama" in model_name_lower or "baichuan" in model_name_lower:
            return ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        else:
            # 默认选择常见的注意力层
            return ["q_proj", "k_proj", "v_proj", "o_proj"]
    
    def setup_lora(self):
        """设置LoRA配置"""
        target_modules = self._get_target_modules()
        
        print(f"🔧 配置LoRA参数:")
        print(f"  - rank (r): {self.lora_r}")
        print(f"  - alpha: {self.lora_alpha}")
        print(f"  - dropout: {self.lora_dropout}")
        print(f"  - target_modules: {target_modules}")
        
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=self.lora_r,
            lora_alpha=self.lora_alpha,
            lora_dropout=self.lora_dropout,
            target_modules=target_modules,
            bias="none"
        )
        
        # 应用LoRA
        self.model = get_peft_model(self.model, lora_config)
        
        # 打印可训练参数
        self.model.print_trainable_parameters()
        
        print("✅ LoRA配置完成")
    
    def train(
        self,
        train_dataset: Dataset,
        eval_dataset: Optional[Dataset] = None,
        num_epochs: int = 3,
        per_device_train_batch_size: int = 4,
        per_device_eval_batch_size: int = 4,
        gradient_accumulation_steps: int = 4,
        learning_rate: float = 2e-4,
        warmup_steps: int = 100,
        logging_steps: int = 10,
        save_steps: int = 500,
        eval_steps: Optional[int] = None,
        save_total_limit: int = 3,
        fp16: bool = True,
        **kwargs
    ):
        """
        开始训练
        
        Args:
            train_dataset: 训练数据集
            eval_dataset: 验证数据集（可选）
            num_epochs: 训练轮数
            per_device_train_batch_size: 每设备训练批次大小
            per_device_eval_batch_size: 每设备验证批次大小
            gradient_accumulation_steps: 梯度累积步数
            learning_rate: 学习率
            warmup_steps: 预热步数
            logging_steps: 日志记录步数
            save_steps: 保存检查点步数
            eval_steps: 验证步数
            save_total_limit: 保存检查点数量限制
            fp16: 是否使用混合精度训练
            **kwargs: 其他训练参数
        """
        # 设置LoRA
        self.setup_lora()
        
        # 创建输出目录
        os.makedirs(self.output_dir, exist_ok=True)
        
        # 训练参数
        training_args = TrainingArguments(
            output_dir=self.output_dir,
            num_train_epochs=num_epochs,
            per_device_train_batch_size=per_device_train_batch_size,
            per_device_eval_batch_size=per_device_eval_batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            learning_rate=learning_rate,
            warmup_steps=warmup_steps,
            logging_steps=logging_steps,
            save_steps=save_steps,
            eval_steps=eval_steps or save_steps,
            evaluation_strategy="steps" if eval_dataset else "no",
            save_total_limit=save_total_limit,
            fp16=fp16 and torch.cuda.is_available(),
            load_best_model_at_end=True if eval_dataset else False,
            report_to="none",  # 不使用wandb等工具
            **kwargs
        )
        
        # 数据整理器
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=False  # 因果语言模型不使用MLM
        )
        
        # 创建Trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=data_collator,
            tokenizer=self.tokenizer
        )
        
        print("🚀 开始训练...")
        print(f"训练参数:")
        print(f"  - 训练轮数: {num_epochs}")
        print(f"  - 批次大小: {per_device_train_batch_size}")
        print(f"  - 梯度累积: {gradient_accumulation_steps}")
        print(f"  - 学习率: {learning_rate}")
        print(f"  - 输出目录: {self.output_dir}")
        
        # 开始训练
        trainer.train()
        
        # 保存最终模型
        print(f"💾 保存模型到: {self.output_dir}")
        trainer.save_model()
        self.tokenizer.save_pretrained(self.output_dir)
        
        print("✅ 训练完成！")
    
    def save_model(self, path: Optional[str] = None):
        """保存模型"""
        save_path = path or self.output_dir
        os.makedirs(save_path, exist_ok=True)
        self.model.save_pretrained(save_path)
        self.tokenizer.save_pretrained(save_path)
        print(f"✅ 模型已保存到: {save_path}")

