#!/usr/bin/env python3
"""
快速对比不同 rank 的结果
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

try:
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    from rouge_score import rouge_scorer
    import nltk
    nltk.download('punkt', quiet=True)
    from nltk.tokenize import word_tokenize
except ImportError:
    print("Installing required packages...")
    import subprocess
    subprocess.run([sys.executable, "-m", "pip", "install", "nltk", "rouge-score"], check=True)
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    from rouge_score import rouge_scorer
    import nltk
    nltk.download('punkt', quiet=True)
    from nltk.tokenize import word_tokenize


def evaluate_predictions(pred_file):
    """评估单个预测文件"""
    with open(pred_file, 'r', encoding='utf-8') as f:
        predictions = [json.loads(line) for line in f]
    
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    smooth = SmoothingFunction()
    
    bleu_scores = []
    rouge_l_scores = []
    
    for pred in predictions:
        answer = pred['answer']
        ground_truth = pred['ground_truth']
        
        # BLEU-4
        ref_tokens = word_tokenize(ground_truth.lower())
        hyp_tokens = word_tokenize(answer.lower())
        bleu = sentence_bleu([ref_tokens], hyp_tokens, 
                            smoothing_function=smooth.method1)
        bleu_scores.append(bleu)
        
        # ROUGE-L
        rouge_scores = scorer.score(ground_truth, answer)
        rouge_l_scores.append(rouge_scores['rougeL'].fmeasure)
    
    return {
        'bleu4': sum(bleu_scores) / len(bleu_scores),
        'rouge_l': sum(rouge_l_scores) / len(rouge_l_scores),
        'count': len(predictions)
    }


def main():
    base_dir = Path(__file__).parent.parent.parent
    
    # 评估不同 rank 的结果
    results = {}
    
    files = {
        'rank=8': base_dir / 'results/phase2_dra_comparison/predictions_rank_8.jsonl',
        'rank=16': base_dir / 'results/phase2_dra_comparison/predictions_rank_16.jsonl',
        'rank=32': base_dir / 'results/phase1_ragas/predictions.jsonl',
    }
    
    print("=" * 70)
    print("DRA Rank Comparison")
    print("=" * 70)
    print()
    
    for name, file_path in files.items():
        if file_path.exists():
            print(f"Evaluating {name}...")
            metrics = evaluate_predictions(file_path)
            results[name] = metrics
        else:
            print(f"⚠️  {name} not found: {file_path}")
    
    print()
    print("=" * 70)
    print("Results Summary")
    print("=" * 70)
    print()
    print(f"{'Rank':<15} {'BLEU-4':>10} {'ROUGE-L':>10} {'Samples':>10}")
    print("-" * 70)
    
    for name, metrics in results.items():
        print(f"{name:<15} {metrics['bleu4']:>10.4f} {metrics['rouge_l']:>10.4f} {metrics['count']:>10}")
    
    # 计算差异
    if len(results) >= 2:
        print()
        print("=" * 70)
        print("Insights")
        print("=" * 70)
        
        if 'rank=8' in results and 'rank=32' in results:
            bleu_diff = results['rank=8']['bleu4'] - results['rank=32']['bleu4']
            rouge_diff = results['rank=8']['rouge_l'] - results['rank=32']['rouge_l']
            
            print(f"\n📊 rank=8 vs rank=32:")
            print(f"  BLEU-4:  {bleu_diff:+.4f} ({bleu_diff/results['rank=32']['bleu4']*100:+.1f}%)")
            print(f"  ROUGE-L: {rouge_diff:+.4f} ({rouge_diff/results['rank=32']['rouge_l']*100:+.1f}%)")
        
        if 'rank=16' in results and 'rank=32' in results:
            bleu_diff = results['rank=16']['bleu4'] - results['rank=32']['bleu4']
            rouge_diff = results['rank=16']['rouge_l'] - results['rank=32']['rouge_l']
            
            print(f"\n📊 rank=16 vs rank=32:")
            print(f"  BLEU-4:  {bleu_diff:+.4f} ({bleu_diff/results['rank=32']['bleu4']*100:+.1f}%)")
            print(f"  ROUGE-L: {rouge_diff:+.4f} ({rouge_diff/results['rank=32']['rouge_l']*100:+.1f}%)")
        
        # 判断 DRA 是否有价值
        if 'rank=8' in results and 'rank=32' in results:
            rouge_drop = (results['rank=32']['rouge_l'] - results['rank=8']['rouge_l']) / results['rank=32']['rouge_l']
            
            print()
            if rouge_drop > 0.30:
                print("✅ DRA 非常有价值！rank 对性能影响显著 (>30% 差距)")
                print("   → 论文重点：Dynamic Rank Adaptation for Quality-Efficiency Trade-off")
            elif rouge_drop > 0.10:
                print("📊 DRA 有一定价值，rank 有中等影响 (10-30% 差距)")
                print("   → 论文可以讨论 DRA 的适用场景")
            else:
                print("⚠️  Rank 影响较小 (<10% 差距)")
                print("   → 可能需要调整论文角度，或测试更小的 rank")
        
        # 如果有 rank=16，分析中间值表现
        if 'rank=8' in results and 'rank=16' in results and 'rank=32' in results:
            r8_rouge = results['rank=8']['rouge_l']
            r16_rouge = results['rank=16']['rouge_l']
            r32_rouge = results['rank=32']['rouge_l']
            
            # 检查是否线性
            expected_r16 = (r8_rouge + r32_rouge) / 2
            actual_r16 = r16_rouge
            
            print()
            print("📈 Rank 性能曲线分析:")
            print(f"  rank=8:  ROUGE-L = {r8_rouge:.4f}")
            print(f"  rank=16: ROUGE-L = {r16_rouge:.4f} (预期: {expected_r16:.4f})")
            print(f"  rank=32: ROUGE-L = {r32_rouge:.4f}")
            
            if abs(actual_r16 - expected_r16) < 0.02:
                print("  → 性能与 rank 呈线性关系")
            elif actual_r16 > expected_r16:
                print("  → rank=16 表现优于预期！可能是最佳性价比")
            else:
                print("  → rank=16 表现低于预期，可能存在非线性效应")


if __name__ == "__main__":
    main()
