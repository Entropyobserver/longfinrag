#!/usr/bin/env python3
"""
本地评估脚本 - 使用BLEU/ROUGE等客观指标评估RAG系统
不需要API调用，快速得到评估结果
"""

import json
import numpy as np
from pathlib import Path
from typing import List, Dict
from collections import defaultdict
import sys

# 添加项目路径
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


class LocalEvaluator:
    """使用本地方法评估RAG系统性能"""
    
    def __init__(self):
        self.rouge_scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
        self.smoothing = SmoothingFunction()
    
    def calculate_bleu(self, reference: str, hypothesis: str) -> Dict[str, float]:
        """计算BLEU分数"""
        try:
            ref_tokens = word_tokenize(reference.lower())
            hyp_tokens = word_tokenize(hypothesis.lower())
            
            # 计算BLEU-1到BLEU-4
            bleu_scores = {}
            for n in range(1, 5):
                weights = tuple([1/n] * n + [0] * (4-n))
                score = sentence_bleu(
                    [ref_tokens], 
                    hyp_tokens, 
                    weights=weights,
                    smoothing_function=self.smoothing.method1
                )
                bleu_scores[f'bleu{n}'] = score
            
            return bleu_scores
        except Exception as e:
            print(f"BLEU calculation error: {e}")
            return {f'bleu{n}': 0.0 for n in range(1, 5)}
    
    def calculate_rouge(self, reference: str, hypothesis: str) -> Dict[str, float]:
        """计算ROUGE分数"""
        try:
            scores = self.rouge_scorer.score(reference, hypothesis)
            return {
                'rouge1_f': scores['rouge1'].fmeasure,
                'rouge1_p': scores['rouge1'].precision,
                'rouge1_r': scores['rouge1'].recall,
                'rouge2_f': scores['rouge2'].fmeasure,
                'rouge2_p': scores['rouge2'].precision,
                'rouge2_r': scores['rouge2'].recall,
                'rougeL_f': scores['rougeL'].fmeasure,
                'rougeL_p': scores['rougeL'].precision,
                'rougeL_r': scores['rougeL'].recall,
            }
        except Exception as e:
            print(f"ROUGE calculation error: {e}")
            return {k: 0.0 for k in ['rouge1_f', 'rouge1_p', 'rouge1_r', 
                                      'rouge2_f', 'rouge2_p', 'rouge2_r',
                                      'rougeL_f', 'rougeL_p', 'rougeL_r']}
    
    def calculate_exact_match(self, reference: str, hypothesis: str) -> float:
        """计算精确匹配分数"""
        return 1.0 if reference.strip().lower() == hypothesis.strip().lower() else 0.0
    
    def calculate_token_overlap(self, reference: str, hypothesis: str) -> Dict[str, float]:
        """计算词汇重叠度"""
        try:
            ref_tokens = set(word_tokenize(reference.lower()))
            hyp_tokens = set(word_tokenize(hypothesis.lower()))
            
            if len(ref_tokens) == 0 or len(hyp_tokens) == 0:
                return {'precision': 0.0, 'recall': 0.0, 'f1': 0.0}
            
            overlap = len(ref_tokens & hyp_tokens)
            precision = overlap / len(hyp_tokens) if len(hyp_tokens) > 0 else 0.0
            recall = overlap / len(ref_tokens) if len(ref_tokens) > 0 else 0.0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
            
            return {'precision': precision, 'recall': recall, 'f1': f1}
        except Exception as e:
            print(f"Token overlap error: {e}")
            return {'precision': 0.0, 'recall': 0.0, 'f1': 0.0}
    
    def evaluate_prediction(self, prediction: Dict) -> Dict:
        """评估单个预测"""
        reference = prediction.get('ground_truth', '') or prediction.get('gold_answer', '')
        hypothesis = prediction.get('answer', '')
        
        if not reference or not hypothesis:
            return None
        
        results = {
            'question': prediction['question'],
            'reference_answer': reference,
            'rag_answer': hypothesis,
            'doc_id': prediction.get('doc_id', 'unknown'),
            'year': prediction.get('year', 'unknown'),
        }
        
        # BLEU分数
        bleu_scores = self.calculate_bleu(reference, hypothesis)
        results.update(bleu_scores)
        
        # ROUGE分数
        rouge_scores = self.calculate_rouge(reference, hypothesis)
        results.update(rouge_scores)
        
        # 精确匹配
        results['exact_match'] = self.calculate_exact_match(reference, hypothesis)
        
        # 词汇重叠
        overlap = self.calculate_token_overlap(reference, hypothesis)
        results['token_precision'] = overlap['precision']
        results['token_recall'] = overlap['recall']
        results['token_f1'] = overlap['f1']
        
        # 答案长度比例
        results['length_ratio'] = len(hypothesis) / len(reference) if len(reference) > 0 else 0.0
        
        return results
    
    def evaluate_all(self, predictions_file: str) -> Dict:
        """评估所有预测"""
        print(f"\n{'='*70}")
        print("本地评估 - 使用BLEU/ROUGE客观指标")
        print(f"{'='*70}\n")
        
        # 加载predictions
        print(f"Loading predictions from {predictions_file}...")
        with open(predictions_file, 'r', encoding='utf-8') as f:
            predictions = [json.loads(line) for line in f]
        print(f"✓ Loaded {len(predictions)} predictions\n")
        
        # 评估每个预测
        all_results = []
        category_scores = defaultdict(lambda: defaultdict(list))
        year_scores = defaultdict(lambda: defaultdict(list))
        
        print("Evaluating predictions...")
        for i, pred in enumerate(predictions, 1):
            if i % 20 == 0:
                print(f"  Progress: {i}/{len(predictions)}")
            
            result = self.evaluate_prediction(pred)
            if result:
                all_results.append(result)
                
                # 按年份和文档分组
                year = result.get('year', 'unknown')
                
                # 收集关键指标
                for key in ['bleu1', 'bleu2', 'bleu4', 'rouge1_f', 'rouge2_f', 
                           'rougeL_f', 'token_f1', 'exact_match']:
                    if key in result:
                        year_scores[year][key].append(result[key])
        
        print(f"✓ Evaluated {len(all_results)} predictions\n")
        
        # 计算总体统计
        overall_stats = self._calculate_statistics(all_results)
        
        # 计算按年份统计
        year_stats = {}
        for year, scores in year_scores.items():
            year_stats[year] = {
                metric: {
                    'mean': np.mean(values),
                    'std': np.std(values),
                    'min': np.min(values),
                    'max': np.max(values)
                }
                for metric, values in scores.items()
            }
        
        return {
            'overall': overall_stats,
            'by_year': year_stats,
            'detailed_results': all_results,
            'num_samples': len(all_results)
        }
    
    def _calculate_statistics(self, results: List[Dict]) -> Dict:
        """计算统计数据"""
        metrics = defaultdict(list)
        
        for result in results:
            for key, value in result.items():
                if isinstance(value, (int, float)) and key not in ['doc_id', 'year']:
                    metrics[key].append(value)
        
        stats = {}
        for metric, values in metrics.items():
            stats[metric] = {
                'mean': np.mean(values),
                'std': np.std(values),
                'min': np.min(values),
                'max': np.max(values),
                'median': np.median(values)
            }
        
        return stats
    
    def display_results(self, results: Dict):
        """显示评估结果"""
        print(f"\n{'='*70}")
        print("评估结果总结")
        print(f"{'='*70}\n")
        
        print(f"总样本数: {results['num_samples']}\n")
        
        print("主要指标平均分:")
        print(f"{'指标':<25} {'平均分':<10} {'标准差':<10} {'最小值':<10} {'最大值':<10}")
        print("-" * 70)
        
        key_metrics = [
            ('BLEU-1', 'bleu1'),
            ('BLEU-2', 'bleu2'),
            ('BLEU-4', 'bleu4'),
            ('ROUGE-1 F1', 'rouge1_f'),
            ('ROUGE-2 F1', 'rouge2_f'),
            ('ROUGE-L F1', 'rougeL_f'),
            ('Token F1', 'token_f1'),
            ('Exact Match', 'exact_match'),
        ]
        
        overall = results['overall']
        for name, key in key_metrics:
            if key in overall:
                stats = overall[key]
                print(f"{name:<25} {stats['mean']:<10.4f} {stats['std']:<10.4f} "
                      f"{stats['min']:<10.4f} {stats['max']:<10.4f}")
        
        # 按年份显示
        print(f"\n{'='*70}")
        print("按年份分组统计")
        print(f"{'='*70}\n")
        
        for year in sorted(results['by_year'].keys()):
            print(f"\n年份: {year}")
            print("-" * 50)
            year_data = results['by_year'][year]
            
            for name, key in [('BLEU-4', 'bleu4'), ('ROUGE-L F1', 'rougeL_f'), 
                             ('Token F1', 'token_f1')]:
                if key in year_data:
                    stats = year_data[key]
                    print(f"  {name:<20} {stats['mean']:.4f} ± {stats['std']:.4f}")
        
        print(f"\n{'='*70}\n")
    
    def save_results(self, results: Dict, output_dir: str):
        """保存评估结果"""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # 保存总体结果
        metrics_file = output_path / "local_metrics.json"
        with open(metrics_file, 'w', encoding='utf-8') as f:
            json.dump({
                'overall': results['overall'],
                'by_year': results['by_year'],
                'num_samples': results['num_samples']
            }, f, indent=2, ensure_ascii=False)
        
        # 保存详细结果
        detailed_file = output_path / "detailed_scores.jsonl"
        with open(detailed_file, 'w', encoding='utf-8') as f:
            for result in results['detailed_results']:
                f.write(json.dumps(result, ensure_ascii=False) + '\n')
        
        print(f"Results saved to:")
        print(f"  Summary: {metrics_file}")
        print(f"  Details: {detailed_file}")


def main():
    evaluator = LocalEvaluator()
    
    # 评估predictions
    predictions_file = "results/phase1_ragas/predictions.jsonl"
    
    if not Path(predictions_file).exists():
        print(f"❌ Error: {predictions_file} not found!")
        print("Please run step4_evaluate_ragas.py first to generate predictions.")
        return
    
    results = evaluator.evaluate_all(predictions_file)
    
    # 显示结果
    evaluator.display_results(results)
    
    # 保存结果
    evaluator.save_results(results, "results/phase1_local")
    
    print(f"\n{'='*70}")
    print("本地评估完成！")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
