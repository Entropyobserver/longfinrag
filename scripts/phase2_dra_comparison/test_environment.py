#!/usr/bin/env python3
"""
快速测试脚本 - 验证DRA实验环境

测试系统是否正常工作，只评估5个样本
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import json
import time
import torch

print(f"\n{'='*80}")
print("DRA Experiment Environment Test")
print(f"{'='*80}\n")

# 1. 检查CUDA
print("[1/6] Checking CUDA...")
if torch.cuda.is_available():
    print(f"  ✓ CUDA available")
    print(f"  Device: {torch.cuda.get_device_name(0)}")
    print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
else:
    print("  ⚠️  CUDA not available, using CPU")

# 2. 检查数据文件
print("\n[2/6] Checking data files...")
gold_file = Path("data/test/gold_qa_v1.jsonl")
if gold_file.exists():
    with open(gold_file) as f:
        gold_data = [json.loads(line) for line in f]
    print(f"  ✓ Gold data: {len(gold_data)} samples")
else:
    print(f"  ❌ Gold data not found: {gold_file}")
    sys.exit(1)

# 3. 初始化RAG系统
print("\n[3/6] Initializing RAG system...")
try:
    from oil_rag.core.system_builder import SystemBuilder
    from oil_rag.core.rag_pipeline import DRARAGPipeline
    from oil_rag.models.dynamic_lora import DynamicLoRAModel
    from oil_rag.models.dra_controller import DRAController, FeatureExtractor
    
    # 初始化各组件
    retriever = SystemBuilder.build_hybrid_retriever(use_bm25=True, use_reranker=True)
    
    generator = DynamicLoRAModel(
        base_model_name="meta-llama/Llama-3.1-8B-Instruct",
        r_max=32,
        use_quantization=True
    )
    
    dra_controller = DRAController(r_min=4, r_max=32)
    feature_extractor = FeatureExtractor()
    
    rag_pipeline = DRARAGPipeline(
        retriever=retriever,
        generator=generator,
        dra_controller=dra_controller,
        feature_extractor=feature_extractor
    )
    print("  ✓ RAG pipeline initialized")
except Exception as e:
    print(f"  ❌ Failed to initialize RAG: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# 4. 测试固定秩值
print("\n[4/6] Testing fixed rank...")
test_question = gold_data[0]['question']
print(f"  Test question: {test_question[:60]}...")

for rank in [8, 32]:
    try:
        rag_pipeline.generator.set_rank(rank)
        start = time.time()
        result = rag_pipeline.generate_answer(test_question, use_dra=False)
        elapsed = time.time() - start
        
        answer_preview = result['answer'][:80]
        print(f"\n  Rank {rank}:")
        print(f"    Time: {elapsed:.2f}s")
        print(f"    Answer: {answer_preview}...")
        print(f"    ✓ Success")
    except Exception as e:
        print(f"\n  Rank {rank}:")
        print(f"    ❌ Failed: {e}")

# 5. 测试DRA Controller
print("\n[5/6] Testing DRA Controller...")
try:
    from oil_rag.models.dra_controller import DRAController, FeatureExtractor
    
    dra_controller = DRAController(r_min=4, r_max=32)
    feature_extractor = FeatureExtractor()
    
    # 模拟特征
    import numpy as np
    fake_features = np.random.rand(8).astype(np.float32)
    features_tensor = torch.tensor(fake_features)
    
    predicted_rank = dra_controller.predict_rank(features_tensor)
    print(f"  ✓ DRA Controller working")
    print(f"  Example prediction: rank={predicted_rank}")
except Exception as e:
    print(f"  ❌ DRA Controller failed: {e}")

# 6. 快速评估测试（5个样本）
print("\n[6/6] Running quick evaluation (5 samples)...")
print(f"{'='*80}\n")

from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer

rouge_scorer_obj = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
smoothing = SmoothingFunction()

results = []

for i, item in enumerate(gold_data[:5]):
    try:
        question = item['question']
        reference = item['answer']
        
        # 使用r=16测试
        rag_pipeline.generator.set_rank(16)
        
        start = time.time()
        result = rag_pipeline.generate_answer(question, use_dra=False)
        elapsed = time.time() - start
        
        # 计算ROUGE-L
        rouge_scores = rouge_scorer_obj.score(reference, result['answer'])
        
        print(f"{i+1}/5: {elapsed:.2f}s, ROUGE-L={rouge_scores['rougeL'].fmeasure:.3f}")
        results.append({
            'time': elapsed,
            'rougeL': rouge_scores['rougeL'].fmeasure
        })
    except Exception as e:
        print(f"{i+1}/5: ❌ Failed - {e}")

if results:
    avg_time = sum(r['time'] for r in results) / len(results)
    avg_rouge = sum(r['rougeL'] for r in results) / len(results)
    
    print(f"\n{'='*80}")
    print("Test Results:")
    print(f"{'='*80}")
    print(f"  Samples: {len(results)}/5")
    print(f"  Avg Time: {avg_time:.2f}s")
    print(f"  Avg ROUGE-L: {avg_rouge:.3f}")
    print(f"\n  ✅ System is working!")
    print(f"\n  Estimated time for 200 samples: {avg_time * 200 / 60:.1f} minutes")
    print(f"{'='*80}\n")
else:
    print(f"\n❌ All tests failed\n")

print("\nReady to run full experiments!")
print("\nNext step:")
print("  ./scripts/phase2_dra_comparison/run_all_experiments.sh")
print()
