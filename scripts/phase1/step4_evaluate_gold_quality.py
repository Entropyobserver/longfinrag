#!/usr/bin/env python3
"""
Step 4: 评估Gold数据集质量（简化版）
不需要RAG系统，只用Google Gemini评估QA对质量
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import json
import os
from typing import List, Dict
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_recall
import google.generativeai as genai
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings


class GoldQualityEvaluator:
    
    def __init__(self, api_key: str = None):
        if api_key is None:
            from dotenv import load_dotenv
            project_root = Path(__file__).parent.parent.parent
            env_path = project_root / '.env'
            load_dotenv(dotenv_path=env_path)
            api_key = os.getenv('GOOGLE_API_KEY')
        
        if not api_key:
            raise ValueError("GOOGLE_API_KEY not found in .env file")
        
        genai.configure(api_key=api_key)
        
        self.llm = ChatGoogleGenerativeAI(
            model="gemini-2.0-flash-exp",
            google_api_key=api_key,
            temperature=0.1
        )
        
        self.embeddings = GoogleGenerativeAIEmbeddings(
            model="models/embedding-001",
            google_api_key=api_key
        )
        
    def load_gold_dataset(self, gold_file: str) -> List[Dict]:
        print(f"\n[1/4] Loading Gold dataset from {gold_file}...")
        with open(gold_file, 'r', encoding='utf-8') as f:
            gold_data = [json.loads(line) for line in f]
        print(f"  ✓ Loaded {len(gold_data)} gold QA pairs")
        return gold_data
    
    def load_source_chunks(self, chunks_file: str) -> Dict[str, Dict]:
        print(f"\n[2/4] Loading source documents...")
        chunks_by_id = {}
        with open(chunks_file, 'r', encoding='utf-8') as f:
            for line in f:
                chunk = json.loads(line)
                chunks_by_id[chunk['id']] = chunk
        print(f"  ✓ Loaded {len(chunks_by_id):,} source chunks")
        return chunks_by_id
    
    def prepare_evaluation_data(self, gold_data: List[Dict], chunks_by_id: Dict) -> List[Dict]:
        print(f"\n[3/4] Preparing evaluation data...")
        
        eval_data = []
        missing = 0
        
        for qa in gold_data:
            doc_id = qa['doc_id']
            
            if doc_id in chunks_by_id:
                context_text = chunks_by_id[doc_id]['text']
                eval_data.append({
                    'question': qa['question'],
                    'answer': qa['answer'],
                    'contexts': [context_text],
                    'ground_truth': qa['answer'],
                })
            else:
                missing += 1
        
        if missing > 0:
            print(f"  ⚠️  {missing} documents not found in source")
        
        print(f"  ✓ Prepared {len(eval_data)} evaluation samples")
        return eval_data
    
    def run_evaluation(self, eval_data: List[Dict]) -> Dict:
        print("\n[4/4] Running RAGAs evaluation...")
        print("="*70)
        print("Evaluating Gold Dataset Quality")
        print("="*70)
        print("\nMetrics:")
        print("  • Faithfulness: Are answers faithful to documents?")
        print("  • Answer Relevancy: Do answers address questions?")
        print("  • Context Recall: Is all info in the context?")
        print("="*70)
        
        dataset_dict = {
            'question': [p['question'] for p in eval_data],
            'answer': [p['answer'] for p in eval_data],
            'contexts': [p['contexts'] for p in eval_data],
            'ground_truth': [p['ground_truth'] for p in eval_data]
        }
        
        dataset = Dataset.from_dict(dataset_dict)
        
        print(f"\nEvaluating {len(eval_data)} samples (this may take 10-20 minutes)...")
        
        results = evaluate(
            dataset,
            metrics=[faithfulness, answer_relevancy, context_recall],
            llm=self.llm,
            embeddings=self.embeddings
        )
        
        return results
    
    def save_results(self, results: Dict, eval_data: List[Dict], output_dir: str):
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        metrics_file = output_path / "gold_quality_metrics.json"
        with open(metrics_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        data_file = output_path / "evaluated_samples.jsonl"
        with open(data_file, 'w', encoding='utf-8') as f:
            for sample in eval_data:
                f.write(json.dumps(sample, ensure_ascii=False) + '\n')
        
        print(f"\n✓ Results saved to {output_dir}/")
    
    def display_results(self, results: Dict):
        print("\n" + "="*70)
        print("EVALUATION RESULTS")
        print("="*70)
        
        for metric, score in results.items():
            if isinstance(score, (int, float)):
                status = "✓ Good" if score > 0.7 else "⚠ Needs improvement"
                print(f"{metric:.<45} {score:.4f}  {status}")
        
        print("="*70)
        print("\nInterpretation:")
        print("  >0.8 = Excellent    0.7-0.8 = Good    <0.7 = Needs improvement")


def main():
    print("\n" + "="*70)
    print("Gold Dataset Quality Evaluation")
    print("="*70)
    
    evaluator = GoldQualityEvaluator()
    
    gold_data = evaluator.load_gold_dataset("data/test/gold_qa_v1.jsonl")
    chunks_by_id = evaluator.load_source_chunks("data/index/en_chunks.jsonl")
    eval_data = evaluator.prepare_evaluation_data(gold_data, chunks_by_id)
    
    results = evaluator.run_evaluation(eval_data)
    
    evaluator.display_results(results)
    evaluator.save_results(results, eval_data, "results/phase1_gold_quality")
    
    print("\n" + "="*70)
    print("✅ Evaluation Complete!")
    print("="*70)


if __name__ == "__main__":
    main()
