#!/usr/bin/env python3
"""
在Gold数据集上训练LoRA adapter
目标：让Llama学会基于context回答油气行业问题
"""

import json
import torch
from pathlib import Path
from transformers import (
    AutoModelForCausalLM, 
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model, TaskType
from datasets import Dataset
import sys

sys.path.insert(0, str(Path(__file__).parent.parent.parent))


def load_gold_data(pred_file: str = "results/phase1_ragas/predictions.jsonl"):
    """加载Gold数据集"""
    with open(pred_file) as f:
        data = [json.loads(line) for line in f]
    return data


def format_training_example(item):
    """格式化训练样本：question + contexts → answer"""
    context_text = "\n\n".join(item['contexts'])
    
    # Llama-3.1聊天格式
    prompt = f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>

You are a helpful AI assistant specialized in oil and gas industry. Answer questions based on the provided context. Be concise and accurate.<|eot_id|><|start_header_id|>user<|end_header_id|>

Context:
{context_text}

Question: {item['question']}<|eot_id|><|start_header_id|>assistant<|end_header_id|>

{item['ground_truth']}<|eot_id|>"""
    
    return {"text": prompt}


def prepare_dataset(data):
    """准备训练数据集"""
    formatted_data = [format_training_example(item) for item in data]
    return Dataset.from_list(formatted_data)


def tokenize_function(examples, tokenizer, max_length=1024):
    """Tokenize数据"""
    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=max_length,
        padding="max_length",
        return_tensors="pt"
    )


def main():
    print("=" * 70)
    print("LoRA Training for DRA")
    print("=" * 70)
    print()
    
    # 1. 加载数据
    print("📂 Loading Gold dataset...")
    gold_data = load_gold_data()
    print(f"✓ Loaded {len(gold_data)} QA pairs\n")
    
    # 2. 划分训练/验证集 (80/20)
    split_idx = int(len(gold_data) * 0.8)
    train_data = gold_data[:split_idx]
    val_data = gold_data[split_idx:]
    
    print(f"📊 Split: {len(train_data)} train, {len(val_data)} val\n")
    
    # 3. 准备数据集
    print("🔄 Preparing datasets...")
    train_dataset = prepare_dataset(train_data)
    val_dataset = prepare_dataset(val_data)
    
    # 4. 加载tokenizer
    print("📝 Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        "meta-llama/Llama-3.1-8B-Instruct",
        use_fast=False
    )
    tokenizer.pad_token = tokenizer.eos_token
    
    # 5. Tokenize
    print("🔤 Tokenizing...")
    train_dataset = train_dataset.map(
        lambda x: tokenize_function(x, tokenizer),
        batched=True,
        remove_columns=["text"]
    )
    val_dataset = val_dataset.map(
        lambda x: tokenize_function(x, tokenizer),
        batched=True,
        remove_columns=["text"]
    )
    
    # 6. 加载模型（4-bit量化）
    print("\n🤖 Loading base model (4-bit quantized)...")
    from transformers import BitsAndBytesConfig
    
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4"
    )
    
    model = AutoModelForCausalLM.from_pretrained(
        "meta-llama/Llama-3.1-8B-Instruct",
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.float16
    )
    
    # 7. 配置LoRA
    print("🔧 Configuring LoRA...")
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=32,  # 最大rank
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        bias="none"
    )
    
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    # 8. 训练参数
    print("\n⚙️  Setting up training...")
    output_dir = "models/lora_oil_rag"
    
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=3,  # 3轮足够小数据集
        per_device_train_batch_size=1,  # 8GB显存限制
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=4,  # 模拟batch_size=4
        learning_rate=2e-4,
        warmup_steps=10,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=20,
        save_steps=20,  # 改成和eval_steps一致
        save_total_limit=2,
        fp16=True,
        report_to="none",
        load_best_model_at_end=True,
        metric_for_best_model="loss"
    )
    
    # 9. Data collator
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False  # Causal LM
    )
    
    # 10. 创建Trainer
    print("🎓 Creating trainer...")
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator
    )
    
    # 11. 开始训练！
    print("\n" + "=" * 70)
    print("🚀 Starting training...")
    print("=" * 70)
    print()
    
    trainer.train()
    
    # 12. 保存模型
    print("\n💾 Saving model...")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    
    print("\n" + "=" * 70)
    print("✅ Training complete!")
    print("=" * 70)
    print(f"\nModel saved to: {output_dir}")
    print("\nNext steps:")
    print("1. Test different ranks (r=8, r=16, r=32)")
    print("2. Compare quality vs efficiency")
    print("3. Implement DRA adaptive selection")


if __name__ == "__main__":
    main()
