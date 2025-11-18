#!/usr/bin/env python3

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import json
import os
import torch
from typing import List, Dict
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_correctness,
    answer_relevancy,
    context_recall
)
import google.generativeai as genai
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

# 导入您的RAG系统组件
from oil_rag.core.system_builder import SystemBuilder
from oil_rag.core.rag_pipeline import DRARAGPipeline
from oil_rag.models.dynamic_lora import DynamicLoRAModel
from oil_rag.models.dra_controller import DRAController, FeatureExtractor
from config.config import config


class RAGAsEvaluator:
    
    def __init__(self, api_key: str = None, use_dra: bool = True):
        if api_key is None:
            from dotenv import load_dotenv
            project_root = Path(__file__).parent.parent.parent
            env_path = project_root / '.env'
            load_dotenv(dotenv_path=env_path)
            api_key = os.getenv('GOOGLE_API_KEY')
        
        if not api_key:
            raise ValueError("GOOGLE_API_KEY not found in .env file")
        
        self.api_key = api_key
        self.use_dra = use_dra
        genai.configure(api_key=api_key)
        
        # 使用Gemini作为LLM (用于RAGAs评估)
        self.llm = ChatGoogleGenerativeAI(
            model="gemini-2.0-flash-exp",
            google_api_key=api_key,
            temperature=0.1
        )
        
        # 使用Google的embedding模型 (用于RAGAs评估)
        self.embeddings = GoogleGenerativeAIEmbeddings(
            model="models/embedding-001",
            google_api_key=api_key
        )
        
        # 初始化RAG系统
        print("\nInitializing DRA RAG Pipeline...")
        self.rag_pipeline = self._initialize_rag_system()
        
    def _initialize_rag_system(self) -> DRARAGPipeline:
        """使用SystemBuilder初始化完整的RAG系统"""
        
        device = config.models.device
        print(f"  Using device: {device}")
        
        # 1. 构建HybridRetriever
        print("  Building Hybrid Retriever...")
        retriever = SystemBuilder.build_hybrid_retriever(
            use_bm25=True,
            use_reranker=True,
            device=device
        )
        
        # 2. 加载Dynamic LoRA Generator
        print("  Loading Dynamic LoRA Model...")
        generator = DynamicLoRAModel(
            base_model_name=config.models.generator_model,
            r_max=config.dra.r_max,
            lora_alpha=32,
            target_modules=["q", "v"],
            lora_dropout=config.dra.dropout,
            device=device
        )
        
        # 3. 加载DRA Controller
        print("  Loading DRA Controller...")
        dra_controller = DRAController(
            input_dim=config.dra.input_dim,
            hidden_dims=config.dra.hidden_dims,
            r_min=config.dra.r_min,
            r_max=config.dra.r_max,
            dropout=config.dra.dropout
        )
        # 如果有预训练的controller，可以加载
        # dra_controller.load_state_dict(torch.load("path/to/controller.pt"))
        
        # 4. 构建Feature Extractor
        print("  Building Feature Extractor...")
        feature_extractor = FeatureExtractor()
        
        # 5. 组装RAG Pipeline
        print("  Assembling DRA RAG Pipeline...")
        rag_pipeline = DRARAGPipeline(
            retriever=retriever,
            generator=generator,
            dra_controller=dra_controller,
            feature_extractor=feature_extractor,
            device=device
        )
        
        print("  ✓ RAG Pipeline initialized successfully!")
        return rag_pipeline
        
    def load_gold_dataset(self, gold_file: str) -> List[Dict]:
        print(f"\nLoading gold dataset from {gold_file}...")
        with open(gold_file, 'r', encoding='utf-8') as f:
            gold_data = [json.loads(line) for line in f]
        print(f"✓ Loaded {len(gold_data)} gold QA pairs")
        return gold_data
    
    def generate_rag_predictions(self, gold_data: List[Dict]) -> List[Dict]:
        """使用RAG系统生成预测答案"""
        
        print(f"\nGenerating RAG predictions for {len(gold_data)} questions...")
        print(f"Using DRA: {self.use_dra}")
        print("="*70)
        
        predictions = []
        
        for i, qa in enumerate(gold_data, 1):
            question = qa['question']
            print(f"\n[{i}/{len(gold_data)}] {question[:60]}...")
            
            try:
                # 使用RAG系统生成答案
                result = self.rag_pipeline.generate_answer(
                    query=question,
                    max_length=512,
                    num_beams=4,
                    use_dra=self.use_dra,
                    return_context=True  # 返回检索的上下文
                )
                
                # 提取检索的文档文本
                contexts = [doc['text'] for doc in result.get('context', [])]
                
                predictions.append({
                    'question': question,
                    'answer': result['answer'],  # RAG生成的答案
                    'contexts': contexts,  # RAG检索的上下文
                    'ground_truth': qa['answer'],  # Gold参考答案
                    'doc_id': qa['doc_id'],
                    'year': qa.get('year', 'unknown'),
                    'gold_answer': qa['answer'],  # 保存gold答案用于对比
                    'rank_used': result.get('rank', 0),
                    'confidence': result.get('confidence', 0.0)
                })
                
                print(f"  Generated (rank={result.get('rank', 0)}, conf={result.get('confidence', 0.0):.2f})")
                
            except Exception as e:
                print(f"  ❌ Error: {e}")
                # 如果生成失败，记录错误
                predictions.append({
                    'question': question,
                    'answer': f"[ERROR: {str(e)}]",
                    'contexts': [],
                    'ground_truth': qa['answer'],
                    'doc_id': qa['doc_id'],
                    'year': qa.get('year', 'unknown'),
                    'gold_answer': qa['answer'],
                    'rank_used': -1,
                    'confidence': 0.0
                })
        
        print(f"\n✓ Generated {len(predictions)} predictions")
        return predictions
    
    def run_ragas_evaluation(self, predictions: List[Dict]) -> Dict:
        """使用RAGAs评估RAG系统性能"""
        
        print("\n" + "="*70)
        print("Running RAGAs Evaluation on RAG System")
        print("="*70)
        print("\nThis evaluates your DRA RAG system performance:")
        print("  - Faithfulness: Are RAG answers faithful to retrieved docs?")
        print("  - Answer Relevancy: Do RAG answers address the questions?")
        print("  - Context Recall: Does RAG retrieve all necessary info?")
        print("  - Answer Correctness: How close are RAG answers to Gold answers?")
        print("="*70)
        
        dataset_dict = {
            'question': [p['question'] for p in predictions],
            'answer': [p['answer'] for p in predictions],  # RAG生成的答案
            'contexts': [p['contexts'] for p in predictions],  # RAG检索的上下文
            'ground_truth': [p['ground_truth'] for p in predictions]  # Gold参考答案
        }
        
        dataset = Dataset.from_dict(dataset_dict)
        
        print("\nEvaluating with 4 RAGAs metrics...")
        print("  - Faithfulness (答案忠实度)")
        print("  - Answer Relevancy (答案相关性)")
        print("  - Context Recall (上下文召回率)")
        print("  - Answer Correctness (答案正确性)")
        
        results = evaluate(
            dataset,
            metrics=[
                faithfulness,
                answer_relevancy,
                context_recall,
                answer_correctness
            ],
            llm=self.llm,
            embeddings=self.embeddings
        )
        
        return results
    
    def save_results(self, results, predictions: List[Dict], output_dir: str):
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # 将EvaluationResult转换为dict
        if hasattr(results, 'to_pandas'):
            df = results.to_pandas()
            metrics_dict = {
                'mean_scores': df.mean().to_dict(),
                'detailed_scores': df.to_dict('records')
            }
        else:
            metrics_dict = results  # Fallback to original if already dict
        
        metrics_file = output_path / "ragas_metrics.json"
        with open(metrics_file, 'w', encoding='utf-8') as f:
            json.dump(metrics_dict, f, indent=2, ensure_ascii=False)
        
        predictions_file = output_path / "predictions.jsonl"
        with open(predictions_file, 'w', encoding='utf-8') as f:
            for pred in predictions:
                f.write(json.dumps(pred, ensure_ascii=False) + '\n')
        
        print(f"\nResults saved to:")
        print(f"  Metrics: {metrics_file}")
        print(f"  Predictions: {predictions_file}")
    
    def display_results(self, results):
        
        print("\n" + "="*70)
        print("RAGAs Evaluation Results")
        print("="*70)
        
        # RAGAs返回EvaluationResult对象，转换为dict
        if hasattr(results, 'to_pandas'):
            df = results.to_pandas()
            print(f"\nDetailed Statistics:\n{df.describe()}\n")
            print(f"\nAverage Scores:")
            print(df.mean())
        
        print("="*70)


def main():
    print("\n" + "="*70)
    print("Phase 1 Final Step: RAG System Evaluation with RAGAs")
    print("="*70)
    print("\nThis evaluation measures your DRA RAG system performance")
    print("against the Gold dataset as ground truth.")
    print("="*70)
    
    evaluator = RAGAsEvaluator()
    
    # 加载Gold数据集
    gold_data = evaluator.load_gold_dataset("data/test/gold_qa_v1.jsonl")
    
    # 使用RAG系统生成预测
    predictions_file = "results/phase1_ragas/predictions.jsonl"
    if Path(predictions_file).exists():
        print(f"\n✓ Loading cached predictions from {predictions_file}")
        with open(predictions_file, 'r', encoding='utf-8') as f:
            predictions = [json.loads(line) for line in f]
    else:
        predictions = evaluator.generate_rag_predictions(gold_data)
        # 立即保存预测，避免重新生成
        Path("results/phase1_ragas").mkdir(parents=True, exist_ok=True)
        with open(predictions_file, 'w', encoding='utf-8') as f:
            for pred in predictions:
                f.write(json.dumps(pred, ensure_ascii=False) + '\n')
        print(f"\n✓ Saved predictions to {predictions_file}")
    
    # 运行RAGAs评估
    results = evaluator.run_ragas_evaluation(predictions)
    
    # 显示结果
    evaluator.display_results(results)
    
    # 保存结果
    evaluator.save_results(
        results=results,
        predictions=predictions,
        output_dir="results/phase1_ragas"
    )
    
    print("\n" + "="*70)
    print("RAG System Evaluation Complete!")
    print("="*70)
    print("\nYou now have:")
    print("  ✓ Bronze dataset (1000 auto-generated QA pairs)")
    print("  ✓ Silver dataset (300 LLM-refined QA pairs)")
    print(f"  ✓ Gold dataset ({len(gold_data)} expert-validated QA pairs)")
    print(f"  ✓ RAG system performance scores on {len(gold_data)} test cases")
    print("\nNext steps:")
    print("  1. Review the RAG system performance scores")
    print("  2. Analyze which queries perform well/poorly")
    print("  3. Compare DRA vs baseline approaches")
    print("  4. Iterate on RAG system improvements")


if __name__ == "__main__":
    main()
