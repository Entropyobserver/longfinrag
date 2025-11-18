#!/usr/bin/env python3
"""
快速构建FAISS索引
从已有的embeddings和chunks构建索引供RAG系统使用
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import json
import numpy as np
from oil_rag.retrieval.indexer import FAISSIndexer
from config.config import config

def main():
    print("\n" + "="*70)
    print("Building FAISS Index from Existing Embeddings")
    print("="*70)
    
    # 1. 加载文档
    print("\n[1/4] Loading documents...")
    chunks_file = config.paths.data_dir / "index" / "en_chunks.jsonl"
    documents = []
    with open(chunks_file, 'r', encoding='utf-8') as f:
        for line in f:
            doc = json.loads(line)
            documents.append(doc)
    print(f"  ✓ Loaded {len(documents):,} documents")
    
    # 2. 加载embeddings
    print("\n[2/4] Loading embeddings...")
    embeddings_file = config.paths.data_dir / "index" / "en_embeddings.npy"
    embeddings = np.load(embeddings_file)
    print(f"  ✓ Loaded embeddings shape: {embeddings.shape}")
    
    # 验证数量匹配
    if len(documents) != embeddings.shape[0]:
        print(f"\n  ⚠️  WARNING: Mismatch!")
        print(f"     Documents: {len(documents)}")
        print(f"     Embeddings: {embeddings.shape[0]}")
        min_count = min(len(documents), embeddings.shape[0])
        documents = documents[:min_count]
        embeddings = embeddings[:min_count]
        print(f"  → Using first {min_count} items")
    
    # 3. 构建FAISS索引
    print("\n[3/4] Building FAISS index...")
    indexer = FAISSIndexer(
        dimension=embeddings.shape[1],
        index_type="IVF",  # 使用IVF索引（快速）
        use_gpu=False,
        nlist=100
    )
    
    print("  Training index...")
    indexer.add(embeddings, documents)
    print(f"  ✓ Index built with {indexer.get_index_size():,} vectors")
    
    # 4. 保存索引
    print("\n[4/4] Saving index...")
    indexer.save()
    print(f"  ✓ Saved to {config.paths.faiss_index}")
    print(f"  ✓ Saved to {config.paths.documents_pkl}")
    
    # 5. 测试索引
    print("\n[5/5] Testing index...")
    test_query_embedding = embeddings[0]  # 用第一个文档测试
    results = indexer.search(test_query_embedding, k=5)
    print(f"  ✓ Test search returned {len(results)} results")
    if results:
        print(f"  Top result score: {results[0]['score']:.4f}")
        print(f"  Top result ID: {results[0]['metadata'].get('id', 'N/A')}")
    
    print("\n" + "="*70)
    print("✅ FAISS Index Built Successfully!")
    print("="*70)
    print("\nYou can now run the RAG evaluation:")
    print("  python scripts/phase1/step4_evaluate_ragas.py")
    print()

if __name__ == "__main__":
    main()
