#!/usr/bin/env python3
"""
极速DRA对比实验

策略：复用已有的检索结果（contexts），只重新生成答案
这样可以节省大量检索时间
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import json
import time
import torch
import argparse
from tqdm import tqdm

from oil_rag.models.dynamic_lora import DynamicLoRAModel


def load_existing_predictions(pred_file: str = "results/phase1_ragas/predictions.jsonl"):
    """加载已有的预测结果（包含contexts）"""
    with open(pred_file) as f:
        return [json.loads(line) for line in f]


def initialize_generator(rank: int):
    """只初始化生成器，不需要检索器"""
    print(f"\nInitializing generator with rank={rank}...")
    
    generator = DynamicLoRAModel(
        base_model_name="meta-llama/Llama-3.1-8B-Instruct",
        r_max=32,
        use_quantization=True
    )
    
    generator.set_rank(rank)
    print(f"✓ Generator initialized with rank={rank}\n")
    
    return generator


def generate_answer_only(generator, question: str, contexts: list):
    """只生成答案，不做检索"""
    # 格式化context
    context_text = "\n\n".join(contexts)
    
    # Llama-3.1格式
    prompt = f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>

You are a helpful AI assistant specialized in oil and gas industry. Answer questions based on the provided context. Be concise and accurate.<|eot_id|><|start_header_id|>user<|end_header_id|>

Context:
{context_text}

Question: {question}<|eot_id|><|start_header_id|>assistant<|end_header_id|>

"""
    
    inputs = generator.tokenizer(
        prompt,
        return_tensors="pt",
        max_length=2048,
        truncation=True,
        padding=True
    ).to(generator.device)
    
    with torch.no_grad():
        outputs = generator.generate(
            input_ids=inputs['input_ids'],
            attention_mask=inputs['attention_mask'],
            max_length=256,  # 缩短，加快速度
            num_beams=1,     # 贪心搜索，最快
            early_stopping=True,
            do_sample=False  # 确定性输出
        )
    
    # 解码
    full_text = generator.tokenizer.decode(outputs[0], skip_special_tokens=True)
    if "<|start_header_id|>assistant<|end_header_id|>" in full_text:
        answer = full_text.split("<|start_header_id|>assistant<|end_header_id|>")[-1].strip()
    else:
        prompt_length = inputs['input_ids'].shape[1]
        answer_ids = outputs[0][prompt_length:]
        answer = generator.tokenizer.decode(answer_ids, skip_special_tokens=True)
    
    return answer


def regenerate_with_rank(existing_preds, rank: int):
    """用新的秩值重新生成答案"""
    print(f"Regenerating {len(existing_preds)} answers with rank={rank}...")
    print("Using existing contexts (no retrieval needed)")
    print(f"Settings: num_beams=1 (greedy), max_length=256\n")
    
    generator = initialize_generator(rank)
    
    new_predictions = []
    timings = []
    
    # 强制启用进度条并实时输出
    for idx, item in enumerate(tqdm(existing_preds, desc=f"Rank {rank}", 
                                     disable=False, dynamic_ncols=True,
                                     mininterval=1.0)):
        try:
            start_time = time.time()
            
            # 每10个样本输出一次
            if idx % 10 == 0:
                print(f"\n[{idx}/{len(existing_preds)}] Processing...", flush=True)
            
            answer = generate_answer_only(
                generator,
                item['question'],
                item['contexts']
            )
            
            elapsed = time.time() - start_time
            timings.append(elapsed)
            
            new_predictions.append({
                'question': item['question'],
                'answer': answer,
                'contexts': item['contexts'],
                'ground_truth': item['ground_truth'],
                'doc_id': item.get('doc_id', ''),
                'year': item.get('year', 0),
                'rank_used': rank,
                'time_seconds': elapsed
            })
        except Exception as e:
            print(f"\nError: {e}")
            continue
    
    # 统计
    if timings:
        avg_time = sum(timings) / len(timings)
        total_time = sum(timings)
        print(f"\n✓ Generated {len(new_predictions)} answers")
        print(f"  Avg time: {avg_time:.3f}s per sample")
        print(f"  Total time: {total_time/60:.1f} minutes")
        print(f"  Speedup estimate: {79.05/avg_time:.1f}x faster!\n")
    
    return new_predictions


def save_predictions(predictions, rank: int, output_dir: str = "results/phase2_dra_comparison"):
    """保存预测结果"""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    pred_file = output_path / f"predictions_rank_{rank}.jsonl"
    with open(pred_file, 'w', encoding='utf-8') as f:
        for pred in predictions:
            f.write(json.dumps(pred, ensure_ascii=False) + '\n')
    
    print(f"✓ Predictions saved to: {pred_file}\n")


def main():
    parser = argparse.ArgumentParser(description='Fast DRA comparison (reuse contexts)')
    parser.add_argument('--rank', type=int, required=True,
                       choices=[8, 16, 32],
                       help='LoRA rank to use')
    parser.add_argument('--source', type=str,
                       default='results/phase1_ragas/predictions.jsonl',
                       help='Source predictions file (with contexts)')
    parser.add_argument('--output-dir', type=str,
                       default='results/phase2_dra_comparison',
                       help='Output directory')
    
    args = parser.parse_args()
    
    print("="*80)
    print(f"FAST DRA Comparison - Rank r={args.rank}")
    print("="*80)
    print("\n🚀 Speed optimization:")
    print("  - Reusing existing contexts (no retrieval)")
    print("  - Greedy decoding (num_beams=1)")
    print("  - Shorter max_length (256 tokens)")
    print()
    
    # 1. 加载已有结果
    print(f"Loading existing predictions from: {args.source}")
    existing_preds = load_existing_predictions(args.source)
    print(f"✓ Loaded {len(existing_preds)} predictions with contexts\n")
    
    # 2. 重新生成答案
    new_predictions = regenerate_with_rank(existing_preds, args.rank)
    
    # 3. 保存
    save_predictions(new_predictions, args.rank, args.output_dir)
    
    print("="*80)
    print("✅ Complete!")
    print("="*80)
    print(f"\nNext: Evaluate with")
    print(f"  python scripts/phase1/step4_evaluate_local.py")
    print()


if __name__ == "__main__":
    main()
