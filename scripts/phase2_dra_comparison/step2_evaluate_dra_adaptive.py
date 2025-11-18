#!/usr/bin/env python3
"""
DRA对比实验 - Step 2: DRA自适应评估

评估DRA动态秩值选择的性能和效率

使用方法:
    python step2_evaluate_dra_adaptive.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import json
import time
import torch
import numpy as np
from typing import List, Dict
from tqdm import tqdm
from collections import Counter

from oil_rag.core.system_builder import SystemBuilder
from oil_rag.models.dra_controller import DRAController, FeatureExtractor

# 本地评估指标
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer


class DRAAdaptiveEvaluator:
    
    def __init__(self):
        self.rouge_scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
        self.smoothing = SmoothingFunction()
        
        print(f"\n{'='*80}")
        print(f"DRA Adaptive Evaluation")
        print(f"{'='*80}\n")
        
        # 初始化RAG系统
        print("[1/4] Building RAG System with DRA...")
        self.builder = SystemBuilder()
        self.rag_pipeline = self.builder.build_complete_system()
        
        # 初始化DRA Controller
        print("[2/4] Initializing DRA Controller...")
        self.dra_controller = DRAController(
            input_dim=8,
            hidden_dims=[32, 16],
            r_min=4,
            r_max=32
        )
        
        # 如果有预训练的DRA权重，加载它
        dra_weights_path = "models/dra_controller.pt"
        if Path(dra_weights_path).exists():
            print(f"  ✓ Loading DRA weights from {dra_weights_path}")
            self.dra_controller.load_state_dict(torch.load(dra_weights_path))
        else:
            print("  ℹ Using random initialized DRA controller")
        
        self.dra_controller.eval()
        
        # 特征提取器
        self.feature_extractor = FeatureExtractor()
        
        self.timings = []
        self.rank_selections = []
        
    def load_gold_data(self, gold_file: str) -> List[Dict]:
        """加载Gold数据集"""
        print(f"\n[3/4] Loading Gold dataset: {gold_file}")
        with open(gold_file, 'r', encoding='utf-8') as f:
            data = [json.loads(line) for line in f]
        print(f"  ✓ Loaded {len(data)} samples\n")
        return data
    
    def evaluate_sample(self, question: str, reference: str) -> Dict:
        """评估单个样本，使用DRA动态选择秩值"""
        # 先做检索获取特征
        retrieved_docs = self.rag_pipeline.retriever.retrieve(question, top_k=10)
        retrieval_scores = [doc['score'] for doc in retrieved_docs]
        
        # 重排序
        reranked_docs = self.rag_pipeline.reranker.rerank(question, retrieved_docs, top_k=5)
        rerank_scores = [doc['rerank_score'] for doc in reranked_docs]
        
        # 提取特征
        features = self.feature_extractor.extract_query_features(
            query=question,
            retrieval_scores=retrieval_scores,
            rerank_scores=rerank_scores
        )
        
        # DRA预测秩值
        features_tensor = torch.tensor(features, dtype=torch.float32)
        predicted_rank = self.dra_controller.predict_rank(features_tensor)
        self.rank_selections.append(predicted_rank)
        
        # 设置秩值
        self.rag_pipeline.generator.set_rank(predicted_rank)
        
        # 计时开始
        start_time = time.time()
        
        # 生成答案（已经做过检索，直接生成）
        context_text = "\n\n".join([doc['text'] for doc in reranked_docs])
        
        # 使用Llama格式的prompt
        if self.rag_pipeline.generator.is_decoder_only:
            prompt = f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>

You are a helpful AI assistant specialized in oil and gas industry. Answer questions based on the provided context. Be concise and accurate.<|eot_id|><|start_header_id|>user<|end_header_id|>

Context:
{context_text}

Question: {question}<|eot_id|><|start_header_id|>assistant<|end_header_id|>

"""
        else:
            prompt = f"Context: {context_text}\n\nQuestion: {question}\nAnswer:"
        
        # 生成
        inputs = self.rag_pipeline.generator.tokenizer(
            prompt,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=2048
        ).to(self.rag_pipeline.generator.device)
        
        with torch.no_grad():
            outputs = self.rag_pipeline.generator.generate(
                input_ids=inputs['input_ids'],
                attention_mask=inputs['attention_mask'],
                max_length=256,
                num_beams=4,
                early_stopping=True
            )
        
        # 解码
        if self.rag_pipeline.generator.is_decoder_only:
            full_text = self.rag_pipeline.generator.tokenizer.decode(outputs[0], skip_special_tokens=True)
            if "<|start_header_id|>assistant<|end_header_id|>" in full_text:
                answer = full_text.split("<|start_header_id|>assistant<|end_header_id|>")[-1].strip()
            else:
                prompt_length = inputs['input_ids'].shape[1]
                answer_ids = outputs[0][prompt_length:]
                answer = self.rag_pipeline.generator.tokenizer.decode(answer_ids, skip_special_tokens=True)
        else:
            answer = self.rag_pipeline.generator.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # 计时结束
        elapsed_time = time.time() - start_time
        self.timings.append(elapsed_time)
        
        # 计算指标
        metrics = self._compute_metrics(reference, answer)
        
        return {
            'question': question,
            'reference': reference,
            'prediction': answer,
            'contexts': [doc['text'][:200] for doc in reranked_docs],
            'rank_used': predicted_rank,
            'features': features.tolist(),
            'retrieval_scores': retrieval_scores[:5],
            'rerank_scores': rerank_scores[:5],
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
        print(f"[4/4] Evaluating {len(gold_data)} samples with DRA adaptive...")
        print(f"{'='*80}\n")
        
        results = []
        
        for item in tqdm(gold_data, desc="DRA Adaptive"):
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
        
        # 添加DRA行为分析
        metrics['dra_behavior'] = self._analyze_dra_behavior(results)
        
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
            'method': 'DRA_Adaptive',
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
    
    def _analyze_dra_behavior(self, results: List[Dict]) -> Dict:
        """分析DRA的秩值选择行为"""
        ranks = [r['rank_used'] for r in results]
        rank_counter = Counter(ranks)
        
        # 按类别分组
        rank_by_category = {}
        for result in results:
            cat = result.get('category', 'unknown')
            if cat not in rank_by_category:
                rank_by_category[cat] = []
            rank_by_category[cat].append(result['rank_used'])
        
        category_stats = {}
        for cat, cat_ranks in rank_by_category.items():
            category_stats[cat] = {
                'mean_rank': np.mean(cat_ranks),
                'std_rank': np.std(cat_ranks),
                'min_rank': np.min(cat_ranks),
                'max_rank': np.max(cat_ranks)
            }
        
        return {
            'rank_distribution': dict(rank_counter),
            'rank_statistics': {
                'mean': np.mean(ranks),
                'std': np.std(ranks),
                'median': np.median(ranks),
                'min': np.min(ranks),
                'max': np.max(ranks)
            },
            'category_statistics': category_stats,
            'efficiency_estimate': {
                'avg_rank_ratio': np.mean(ranks) / 32.0,
                'parameter_savings_percent': (1 - np.mean(ranks) / 32.0) * 100
            }
        }
    
    def save_results(self, results: Dict, output_dir: str):
        """保存结果"""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # 保存总体指标
        metrics_file = output_path / "dra_adaptive_metrics.json"
        with open(metrics_file, 'w', encoding='utf-8') as f:
            json.dump({
                'method': results['method'],
                'num_samples': results['num_samples'],
                'metrics': results['metrics']
            }, f, indent=2, ensure_ascii=False)
        
        # 保存详细结果
        details_file = output_path / "dra_adaptive_details.jsonl"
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
        print(f"EVALUATION SUMMARY - DRA Adaptive")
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
        
        print("\n🎯 DRA Behavior:")
        dra = metrics['dra_behavior']
        rank_stats = dra['rank_statistics']
        print(f"  Avg Rank:    {rank_stats['mean']:.1f} (±{rank_stats['std']:.1f})")
        print(f"  Rank Range:  {rank_stats['min']:.0f} - {rank_stats['max']:.0f}")
        print(f"  Median Rank: {rank_stats['median']:.0f}")
        
        print("\n  Rank Distribution:")
        for rank, count in sorted(dra['rank_distribution'].items()):
            percentage = count / results['num_samples'] * 100
            bar = "█" * int(percentage / 2)
            print(f"    r={rank:2d}: {count:3d} ({percentage:5.1f}%) {bar}")
        
        print(f"\n  Parameter Savings: {dra['efficiency_estimate']['parameter_savings_percent']:.1f}%")
        
        print(f"\n{'='*80}\n")


def main():
    # 初始化评估器
    evaluator = DRAAdaptiveEvaluator()
    
    # 加载数据
    gold_data = evaluator.load_gold_data('data/test/gold_qa_v1.jsonl')
    
    # 运行评估
    results = evaluator.run_evaluation(gold_data)
    
    # 显示摘要
    evaluator.display_summary(results)
    
    # 保存结果
    evaluator.save_results(results, 'results/phase2_dra_comparison')
    
    print("✅ DRA Adaptive evaluation complete!\n")


if __name__ == "__main__":
    main()
