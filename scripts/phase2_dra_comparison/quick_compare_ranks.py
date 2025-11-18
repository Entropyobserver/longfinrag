#!/usr/bin/env python3
"""
简化版DRA对比实验

直接复用现有的step4_evaluate_local.py逻辑
只需要修改生成器的秩值设置
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import json
import time
import torch
import argparse
from tqdm import tqdm

# 直接使用现有的predictions.jsonl，重新生成不同秩值的答案
from oil_rag.core.system_builder import SystemBuilder
from oil_rag.models.dynamic_lora import DynamicLoRAModel
from oil_rag.models.dra_controller import DRAController, FeatureExtractor
from oil_rag.core.rag_pipeline import DRARAGPipeline


def load_gold_data(gold_file: str = "data/test/gold_qa_v1.jsonl"):
    """加载Gold数据集"""
    with open(gold_file) as f:
        return [json.loads(line) for line in f]


def initialize_rag_system(rank: int):
    """初始化RAG系统，指定固定秩值"""
    print(f"\nInitializing RAG system with rank={rank}...")
    
    # 构建检索器
    retriever = SystemBuilder.build_hybrid_retriever(use_bm25=True, use_reranker=True)
    
    # 构建生成器
    generator = DynamicLoRAModel(
        base_model_name="meta-llama/Llama-3.1-8B-Instruct",
        r_max=32,
        use_quantization=True
    )
    
    # 设置固定秩值
    generator.set_rank(rank)
    
    # DRA组件（这里不使用，但需要初始化）
    dra_controller = DRAController(r_min=4, r_max=32)
    feature_extractor = FeatureExtractor()
    
    # 组装
    pipeline = DRARAGPipeline(
        retriever=retriever,
        generator=generator,
        dra_controller=dra_controller,
        feature_extractor=feature_extractor
    )
    
    print(f"✓ RAG system initialized with fixed rank={rank}\n")
    return pipeline


def generate_predictions(rag_pipeline, gold_data, rank: int):
    """生成预测结果"""
    print(f"Generating predictions with rank={rank}...")
    print(f"Processing {len(gold_data)} samples...\n")
    
    predictions = []
    timings = []
    
    for item in tqdm(gold_data, desc=f"Rank {rank}"):
        try:
            question = item['question']
            
            start_time = time.time()
            result = rag_pipeline.generate_answer(question, use_dra=False)
            elapsed = time.time() - start_time
            
            timings.append(elapsed)
            
            predictions.append({
                'question': question,
                'answer': result['answer'],
                'contexts': result.get('context', []),
                'ground_truth': item['answer'],
                'doc_id': item.get('doc_id', ''),
                'year': item.get('year', 0),
                'rank_used': rank,
                'time_seconds': elapsed
            })
        except Exception as e:
            print(f"\nError on {item.get('gold_id', 'unknown')}: {e}")
            continue
    
    # 统计信息
    avg_time = sum(timings) / len(timings) if timings else 0
    print(f"\n✓ Generated {len(predictions)} predictions")
    print(f"  Avg time: {avg_time:.3f}s")
    print(f"  Total time: {sum(timings):.1f}s\n")
    
    return predictions


def save_predictions(predictions, rank: int, output_dir: str = "results/phase2_dra_comparison"):
    """保存预测结果"""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    pred_file = output_path / f"predictions_rank_{rank}.jsonl"
    with open(pred_file, 'w', encoding='utf-8') as f:
        for pred in predictions:
            f.write(json.dumps(pred, ensure_ascii=False) + '\n')
    
    print(f"✓ Predictions saved to: {pred_file}\n")
    return pred_file


def main():
    parser = argparse.ArgumentParser(description='Simple DRA comparison experiment')
    parser.add_argument('--rank', type=int, required=True,
                       choices=[8, 16, 32],
                       help='LoRA rank to use (8, 16, or 32)')
    parser.add_argument('--gold-file', type=str,
                       default='data/test/gold_qa_v1.jsonl',
                       help='Gold dataset file')
    parser.add_argument('--output-dir', type=str,
                       default='results/phase2_dra_comparison',
                       help='Output directory')
    
    args = parser.parse_args()
    
    print("="*80)
    print(f"DRA Comparison - Fixed Rank r={args.rank}")
    print("="*80)
    
    # 1. 加载数据
    gold_data = load_gold_data(args.gold_file)
    print(f"Loaded {len(gold_data)} samples from {args.gold_file}")
    
    # 2. 初始化系统
    rag_pipeline = initialize_rag_system(rank=args.rank)
    
    # 3. 生成预测
    predictions = generate_predictions(rag_pipeline, gold_data, args.rank)
    
    # 4. 保存结果
    save_predictions(predictions, args.rank, args.output_dir)
    
    print("="*80)
    print("✅ Complete!")
    print("="*80)
    print("\nNext steps:")
    print("  1. Run with different ranks: --rank 8, --rank 16, --rank 32")
    print("  2. Evaluate predictions: python scripts/phase1/step4_evaluate_local.py")
    print()


if __name__ == "__main__":
    main()
