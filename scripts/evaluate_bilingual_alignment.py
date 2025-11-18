import json
import argparse
import numpy as np
from pathlib import Path
from typing import List, Dict
from collections import defaultdict
import sys

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

try:
    from sentence_transformers import SentenceTransformer
    import faiss
    DEPS_OK = True
except ImportError:
    DEPS_OK = False


class BilingualEvaluator:
    
    def __init__(self, index_path: str, metadata_path: str, model_name: str):
        
        if not DEPS_OK:
            raise ImportError("pip install sentence-transformers faiss-cpu")
        
        print(f"Loading index: {index_path}")
        self.index = faiss.read_index(str(index_path))
        
        print(f"Loading metadata: {metadata_path}")
        with open(metadata_path, 'r', encoding='utf-8') as f:
            self.metadata = json.load(f)
        
        print(f"Loading model: {model_name}")
        self.model = SentenceTransformer(model_name)
        
        print(f"Index: {self.index.ntotal} vectors")
        print(f"Metadata: {len(self.metadata)} entries\n")
    
    def search(self, query: str, k: int = 20) -> List[Dict]:
        
        emb = self.model.encode([query], convert_to_numpy=True)
        emb = emb.astype('float32')
        faiss.normalize_L2(emb)
        
        distances, indices = self.index.search(emb, k)
        
        results = []
        for idx, dist in zip(indices[0], distances[0]):
            if 0 <= idx < len(self.metadata):
                r = self.metadata[idx].copy()
                r['distance'] = float(dist)
                r['similarity'] = float(1 - dist)
                results.append(r)
        
        return results
    
    def evaluate(self, pairs: List[Dict], k_values: List[int]) -> Dict:
        
        total = len(pairs)
        print(f"Evaluating {total} pairs...\n")
        
        hits = {k: 0 for k in k_values}
        rr = []
        conf_hits = defaultdict(lambda: {k: 0 for k in k_values})
        conf_counts = defaultdict(int)
        failures = []
        
        max_k = max(k_values)
        
        for i, pair in enumerate(pairs):
            if (i + 1) % 100 == 0:
                print(f"Progress: {i+1}/{total}")
            
            en_text = pair['en']['text']
            expected_id = pair['no']['id']
            conf = pair['alignment']['confidence']
            score = pair['alignment']['score']
            
            try:
                results = self.search(en_text, k=max_k)
                retrieved_ids = [r['id'] for r in results]
                
                found = False
                rank = -1
                
                for r, doc_id in enumerate(retrieved_ids, 1):
                    if doc_id == expected_id:
                        found = True
                        rank = r
                        break
                
                for k in k_values:
                    if found and rank <= k:
                        hits[k] += 1
                        conf_hits[conf][k] += 1
                
                conf_counts[conf] += 1
                
                if found:
                    rr.append(1.0 / rank)
                else:
                    rr.append(0.0)
                    if len(failures) < 10:
                        failures.append({
                            'en_id': pair['en']['id'],
                            'no_id': expected_id,
                            'conf': conf,
                            'score': score,
                            'en_text': en_text[:100],
                            'no_text': pair['no']['text'][:100],
                            'top3': [
                                {'id': r['id'], 'sim': r['similarity']} 
                                for r in results[:3]
                            ]
                        })
                
            except Exception as e:
                print(f"Error pair {i}: {e}")
                rr.append(0.0)
        
        metrics = {
            'total': total,
            'recall_at_k': {
                f'R@{k}': hits[k] / total if total > 0 else 0.0
                for k in k_values
            },
            'mrr': np.mean(rr) if rr else 0.0,
            'by_conf': {}
        }
        
        for conf in ['high', 'medium', 'low']:
            if conf_counts[conf] > 0:
                metrics['by_conf'][conf] = {
                    'count': conf_counts[conf],
                    'recall': {
                        f'R@{k}': conf_hits[conf][k] / conf_counts[conf]
                        for k in k_values
                    }
                }
        
        metrics['failures'] = failures
        
        return metrics
    
    def print_results(self, m: Dict):
        
        print("\n" + "="*70)
        print("EVALUATION RESULTS")
        print("="*70)
        print(f"Total: {m['total']:,}\n")
        
        print("Overall Recall@K")
        print("-"*70)
        for metric, val in sorted(m['recall_at_k'].items()):
            k = metric.split('@')[1]
            print(f"R@{k:<3}: {val:.4f} ({val*100:5.1f}%)")
        
        print(f"\nMRR: {m['mrr']:.4f}\n")
        
        if m.get('by_conf'):
            print("="*70)
            print("By Confidence")
            print("="*70)
            
            for conf in ['high', 'medium', 'low']:
                if conf in m['by_conf']:
                    data = m['by_conf'][conf]
                    print(f"\n{conf.upper()} ({data['count']} pairs)")
                    for metric, val in sorted(data['recall'].items()):
                        k = metric.split('@')[1]
                        print(f"  R@{k:<3}: {val:.4f} ({val*100:5.1f}%)")
        
        if m.get('failures'):
            print("\n" + "="*70)
            print("Sample Failures")
            print("="*70)
            
            for i, f in enumerate(m['failures'][:5], 1):
                print(f"\n[{i}] Conf: {f['conf']}, Score: {f['score']:.3f}")
                print(f"Expected: {f['no_id']}")
                print(f"EN: {f['en_text']}...")
                print(f"NO: {f['no_text']}...")
                print(f"Top 3:")
                for r in f['top3']:
                    print(f"  {r['id']}: {r['sim']:.3f}")
        
        print("\n" + "="*70)
        print("Assessment")
        print("="*70)
        
        r1 = m['recall_at_k'].get('R@1', 0)
        r20 = m['recall_at_k'].get('R@20', 0)
        
        if r1 > 0.20:
            print("R@1 > 20%: Good")
        elif r1 > 0.10:
            print("R@1 > 10%: Moderate")
        else:
            print("R@1 < 10%: Needs work")
        
        if r20 > 0.70:
            print("R@20 > 70%: Excellent")
        elif r20 > 0.50:
            print("R@20 > 50%: Good")
        else:
            print("R@20 < 50%: Needs work")


def load_pairs(path: str) -> List[Dict]:
    pairs = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            pairs.append(json.loads(line))
    return pairs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--aligned_file', 
                       default='data/processed/aligned/high_quality_pairs.jsonl')
    parser.add_argument('--index_file', 
                       default='models/faiss_index.bin')
    parser.add_argument('--metadata_file',
                       default='models/metadata.json')
    parser.add_argument('--output',
                       default='evaluation_results/high_quality_eval.json')
    parser.add_argument('--k_values', nargs='+', type=int,
                       default=[1, 5, 10, 20])
    parser.add_argument('--model',
                       default='paraphrase-multilingual-mpnet-base-v2')
    
    args = parser.parse_args()
    
    aligned = Path(args.aligned_file)
    index = Path(args.index_file)
    metadata = Path(args.metadata_file)
    output = Path(args.output)
    
    if not aligned.exists():
        print(f"Error: {aligned} not found")
        return
    
    if not index.exists():
        print(f"Error: {index} not found")
        print("Build index first")
        return
    
    if not metadata.exists():
        print(f"Creating metadata from documents.pkl...")
        import pickle
        docs_path = Path('models/documents.pkl')
        if docs_path.exists():
            with open(docs_path, 'rb') as f:
                docs = pickle.load(f)
            metadata_data = []
            for doc in docs:
                metadata_data.append({
                    'id': doc.get('id', doc.get('doc_id', '')),
                    'text': doc.get('text', doc.get('content', '')),
                    'year': doc.get('year', 0),
                    'lang': doc.get('lang', 'no')
                })
            with open(metadata, 'w', encoding='utf-8') as f:
                json.dump(metadata_data, f, ensure_ascii=False, indent=2)
            print(f"Created {metadata}")
        else:
            print(f"Error: {metadata} not found")
            return
    
    print(f"Loading: {aligned}")
    pairs = load_pairs(str(aligned))
    print(f"Loaded: {len(pairs)} pairs\n")
    
    try:
        evaluator = BilingualEvaluator(
            index_path=str(index),
            metadata_path=str(metadata),
            model_name=args.model
        )
    except Exception as e:
        print(f"Error: {e}")
        return
    
    metrics = evaluator.evaluate(pairs, args.k_values)
    
    evaluator.print_results(metrics)
    
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    
    print(f"\n{'='*70}")
    print(f"Saved: {output}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    if not DEPS_OK:
        print("Install: pip install sentence-transformers faiss-cpu")
        sys.exit(1)
    main()