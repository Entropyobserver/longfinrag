#!/usr/bin/env python3
"""
DRA对比实验 - Step 1: 固定秩值评估

评估固定LoRA秩值(r=8, r=16, r=32)的性能和效率

使用方法:
    python step1_evaluate_fixed_rank.py --rank 8
    python step1_evaluate_fixed_rank.py --rank 16
    python step1_evaluate_fixed_rank.py --rank 32
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import json
import argparse
import time
import torch
import numpy as np
from typing import List, Dict
from tqdm import tqdm

from oil_rag.core.system_builder import SystemBuilder
from oil_rag.core.rag_pipeline import DRARAGPipeline
from oil_rag.models.dynamic_lora import DynamicLoRAModel

# 导入辅助函数
import sys
from pathlib import Path
utils_path = Path(__file__).parent
if str(utils_path) not in sys.path:
    sys.path.insert(0, str(utils_path))
from utils import build_rag_pipeline

# 本地评估指标
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer


class FixedRankEvaluator:
    
    def __init__(self, rank: int):
        self.rank = rank
        self.rouge_scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
        self.smoothing = SmoothingFunction()
        
        print(f"\n{'='*80}")
        print(f"Fixed Rank Evaluation (r={rank})")
        print(f"{'='*80}\n")
        
        # 初始化RAG系统
        print("[1/4] Building RAG System...")
        # 延迟到第2步，因为需要先知道rank
        
        # 设置固定秩值
        print(f"[2/4] Setting fixed rank to {rank}...")
        self.rag_pipeline = build_rag_pipeline(r_max=32)
        self.rag_pipeline.generator.set_rank(rank)
        
        # 验证秩值
        current_rank = self.rag_pipeline.generator.current_rank
        print(f"  ✓ Generator rank set to: {current_rank}")
        
        self.timings = []
        
    def load_gold_data(self, gold_file: str) -> List[Dict]:
        """加载Gold数据集"""
        print(f"\n[3/4] Loading Gold dataset: {gold_file}")
        with open(gold_file, 'r', encoding='utf-8') as f:
            data = [json.loads(line) for line in f]
        print(f"  ✓ Loaded {len(data)} samples\n")
        return data
    
    def evaluate_sample(self, question: str, reference: str) -> Dict:
        """评估单个样本"""
        # 计时开始
        start_time = time.time()
        
        # 生成答案
        result = self.rag_pipeline.generate_answer(question, use_dra=False)
        
        # 计时结束
        elapsed_time = time.time() - start_time
        self.timings.append(elapsed_time)
        
        # 计算BLEU和ROUGE
        metrics = self._compute_metrics(reference, result['answer'])
        
        return {
            'question': question,
            'reference': reference,
            'prediction': result['answer'],
            'contexts': result.get('contexts', []),
            'rank_used': result.get('rank_used', self.rank),
            'time_seconds': elapsed_time,
            **metrics
        }
    
    def _compute_metrics(self, reference: str, hypothesis: str) -> Dict:
        """计算BLEU和ROUGE指标"""
        ref_tokens = reference.split()
        hyp_tokens = hypothesis.split()
        
        # BLEU
        bleu_scores = {}
        for n in range(1, 5):
            weights = tuple([1/n] * n + [0] * (4-n))
            score = sentence_bleu(
                [ref_tokens], 
                hyp_tokens, 
                weights=weights,
                smoothing_function=self.smoothing.method1
            )
            bleu_scores[f'bleu_{n}'] = score
        
        # ROUGE
        rouge_scores = self.rouge_scorer.score(reference, hypothesis)
        
        # Token overlap
        ref_set = set(ref_tokens)
        hyp_set = set(hyp_tokens)
        if len(ref_set | hyp_set) > 0:
            token_f1 = 2 * len(ref_set & hyp_set) / (len(ref_set) + len(hyp_set))
        else:
            token_f1 = 0.0
        
        # Exact match
        exact_match = 1.0 if reference.strip() == hypothesis.strip() else 0.0
        
        return {
            **bleu_scores,
            'rouge1_p': rouge_scores['rouge1'].precision,
            'rouge1_r': rouge_scores['rouge1'].recall,
            'rouge1_f': rouge_scores['rouge1'].fmeasure,
            'rouge2_p': rouge_scores['rouge2'].precision,
            'rouge2_r': rouge_scores['rouge2'].recall,
            'rouge2_f': rouge_scores['rouge2'].fmeasure,
            'rougeL_p': rouge_scores['rougeL'].precision,
            'rougeL_r': rouge_scores['rougeL'].recall,
            'rougeL_f': rouge_scores['rougeL'].fmeasure,
            'token_f1': token_f1,
            'exact_match': exact_match
        }
    
    def run_evaluation(self, gold_data: List[Dict]) -> Dict:
        """运行完整评估"""
        print(f"[4/4] Evaluating {len(gold_data)} samples with rank={self.rank}...")
        print(f"{'='*80}\n")
        
        results = []
        
        for item in tqdm(gold_data, desc=f"Rank {self.rank}"):
            try:
                result = self.evaluate_sample(item['question'], item['answer'])
                result['gold_id'] = item.get('gold_id', '')
                result['year'] = item.get('year', 0)
                result['category'] = item.get('category', 'unknown')
                results.append(result)
            except Exception as e:
                print(f"\n⚠️  Error on {item.get('gold_id', 'unknown')}: {e}")
                continue
        
        # 计算总体指标
        metrics = self._aggregate_metrics(results)
        
        # 添加效率指标
        metrics['efficiency'] = {
            'avg_time_seconds': np.mean(self.timings),
            'std_time_seconds': np.std(self.timings),
            'min_time_seconds': np.min(self.timings),
            'max_time_seconds': np.max(self.timings),
            'total_time_seconds': np.sum(self.timings),
            'samples_per_second': len(self.timings) / np.sum(self.timings) if np.sum(self.timings) > 0 else 0
        }
        
        # GPU内存使用
        if torch.cuda.is_available():
            metrics['gpu_memory_mb'] = torch.cuda.max_memory_allocated() / (1024**2)
        
        return {
            'rank': self.rank,
            'num_samples': len(results),
            'metrics': metrics,
            'detailed_results': results
        }
    
    def _aggregate_metrics(self, results: List[Dict]) -> Dict:
        """聚合所有样本的指标"""
        metric_names = [
            'bleu_1', 'bleu_2', 'bleu_3', 'bleu_4',
            'rouge1_f', 'rouge2_f', 'rougeL_f',
            'token_f1', 'exact_match'
        ]
        
        aggregated = {}
        
        for metric in metric_names:
            values = [r[metric] for r in results if metric in r]
            if values:
                aggregated[metric] = {
                    'mean': np.mean(values),
                    'std': np.std(values),
                    'min': np.min(values),
                    'max': np.max(values)
                }
        
        return aggregated
    
    def save_results(self, results: Dict, output_dir: str):
        """保存结果"""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # 保存总体指标
        metrics_file = output_path / f"fixed_rank_{self.rank}_metrics.json"
        with open(metrics_file, 'w', encoding='utf-8') as f:
            json.dump({
                'rank': results['rank'],
                'num_samples': results['num_samples'],
                'metrics': results['metrics']
            }, f, indent=2, ensure_ascii=False)
        
        # 保存详细结果
        details_file = output_path / f"fixed_rank_{self.rank}_details.jsonl"
        with open(details_file, 'w', encoding='utf-8') as f:
            for result in results['detailed_results']:
                f.write(json.dumps(result, ensure_ascii=False) + '\n')
        
        print(f"\n{'='*80}")
        print("RESULTS SAVED")
        print(f"{'='*80}")
        print(f"  Metrics: {metrics_file}")
        print(f"  Details: {details_file}")
    
    def display_summary(self, results: Dict):
        """显示结果摘要"""
        print(f"\n{'='*80}")
        print(f"EVALUATION SUMMARY - Fixed Rank r={self.rank}")
        print(f"{'='*80}\n")
        
        metrics = results['metrics']
        
        print("📊 Quality Metrics:")
        print(f"  BLEU-4:      {metrics['bleu_4']['mean']:.4f} (±{metrics['bleu_4']['std']:.4f})")
        print(f"  ROUGE-1 F1:  {metrics['rouge1_f']['mean']:.4f} (±{metrics['rouge1_f']['std']:.4f})")
        print(f"  ROUGE-L F1:  {metrics['rougeL_f']['mean']:.4f} (±{metrics['rougeL_f']['std']:.4f})")
        print(f"  Token F1:    {metrics['token_f1']['mean']:.4f} (±{metrics['token_f1']['std']:.4f})")
        
        print("\n⚡ Efficiency Metrics:")
        eff = metrics['efficiency']
        print(f"  Avg Time:    {eff['avg_time_seconds']:.3f}s (±{eff['std_time_seconds']:.3f}s)")
        print(f"  Throughput:  {eff['samples_per_second']:.2f} samples/sec")
        print(f"  Total Time:  {eff['total_time_seconds']:.1f}s")
        
        if 'gpu_memory_mb' in metrics:
            print(f"  GPU Memory:  {metrics['gpu_memory_mb']:.1f} MB")
        
        print(f"\n{'='*80}\n")


def main():
    parser = argparse.ArgumentParser(description='Evaluate RAG with fixed LoRA rank')
    parser.add_argument('--rank', type=int, required=True, 
                       help='Fixed LoRA rank (e.g., 8, 16, 32)')
    parser.add_argument('--gold-file', type=str, 
                       default='data/test/gold_qa_v1.jsonl',
                       help='Path to gold dataset')
    parser.add_argument('--output-dir', type=str,
                       default='results/phase2_dra_comparison',
                       help='Output directory for results')
    
    args = parser.parse_args()
    
    # 初始化评估器
    evaluator = FixedRankEvaluator(rank=args.rank)
    
    # 加载数据
    gold_data = evaluator.load_gold_data(args.gold_file)
    
    # 运行评估
    results = evaluator.run_evaluation(gold_data)
    
    # 显示摘要
    evaluator.display_summary(results)
    
    # 保存结果
    evaluator.save_results(results, args.output_dir)
    
    print("✅ Evaluation complete!\n")


if __name__ == "__main__":
    main()
