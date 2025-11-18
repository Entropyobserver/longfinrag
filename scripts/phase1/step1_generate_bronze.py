#!/usr/bin/env python3

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import json
import random
from typing import List, Dict
from tqdm import tqdm


class BronzeQAGenerator:
    
    def __init__(self, chunks_file: str = "data/index/en_chunks.jsonl"):
        self.chunks_file = chunks_file
        self.chunks = []
        
    def load_chunks(self):
        print(f"Loading chunks from {self.chunks_file}...")
        with open(self.chunks_file, 'r', encoding='utf-8') as f:
            self.chunks = [json.loads(line) for line in f]
        print(f"Loaded {len(self.chunks)} chunks")
        
    def filter_suitable_chunks(self) -> List[Dict]:
        suitable = []
        for chunk in self.chunks:
            word_count = chunk.get('word_count', 0)
            text = chunk.get('text', '')
            
            if 50 <= word_count <= 300:
                if chunk.get('numbers') or any(c.isupper() for c in text):
                    suitable.append(chunk)
        
        print(f"Found {len(suitable)} suitable chunks for QA generation")
        return suitable
    
    def generate_fact_based_qa(self, chunk: Dict) -> Dict:
        text = chunk['text']
        chunk_id = chunk['id']
        year = chunk.get('year', 2020)
        
        numbers = chunk.get('numbers', [])
        sentences = text.split('.')
        first_sentence = sentences[0].strip() if sentences else text[:100]
        
        if numbers:
            question = f"What numerical data or statistics are reported in the {year} document regarding: '{first_sentence[:80]}'?"
        else:
            question = f"What information does the {year} report provide about: '{first_sentence[:80]}'?"
        
        return {
            'id': f'bronze_{chunk_id}',
            'question': question,
            'answer': text,
            'doc_id': chunk_id,
            'year': year,
            'category': 'fact_based',
            'difficulty': 'medium',
            'strategy': 'fact_based'
        }
    
    def generate_localization_qa(self, chunk: Dict) -> Dict:
        text = chunk['text']
        chunk_id = chunk['id']
        year = chunk.get('year', 2020)
        section = chunk.get('section', 'general')
        
        words = text.split()
        key_phrase = ' '.join(words[:5]) if len(words) >= 5 else text[:50]
        
        question = f"In the {section} section of the {year} report, what details are provided about '{key_phrase}'?"
        
        return {
            'id': f'bronze_{chunk_id}',
            'question': question,
            'answer': text,
            'doc_id': chunk_id,
            'year': year,
            'category': 'localization',
            'difficulty': 'easy',
            'strategy': 'localization'
        }
    
    def generate_summary_qa(self, chunk: Dict) -> Dict:
        text = chunk['text']
        chunk_id = chunk['id']
        year = chunk.get('year', 2020)
        section = chunk.get('section_normalized', 'operations')
        
        question = f"What are the key points discussed in the {section} section of the {year} annual report?"
        
        return {
            'id': f'bronze_{chunk_id}',
            'question': question,
            'answer': text,
            'doc_id': chunk_id,
            'year': year,
            'category': 'summary',
            'difficulty': 'hard',
            'strategy': 'summary'
        }
    
    def generate_bronze_dataset(self, output_file: str, num_samples: int = 1000) -> str:
        
        print("\n" + "="*70)
        print("Starting Bronze-level QA Generation")
        print("="*70)
        
        self.load_chunks()
        suitable_chunks = self.filter_suitable_chunks()
        
        if len(suitable_chunks) > num_samples:
            sampled_chunks = random.sample(suitable_chunks, num_samples)
        else:
            sampled_chunks = suitable_chunks
            print(f"Warning: Only {len(sampled_chunks)} suitable chunks available")
        
        bronze_qa_pairs = []
        strategies = [
            self.generate_fact_based_qa,
            self.generate_localization_qa,
            self.generate_summary_qa
        ]
        
        print(f"\nGenerating QA pairs from {len(sampled_chunks)} chunks...")
        for chunk in tqdm(sampled_chunks):
            strategy = random.choice(strategies)
            try:
                qa_pair = strategy(chunk)
                bronze_qa_pairs.append(qa_pair)
            except Exception as e:
                print(f"Error processing chunk {chunk.get('id')}: {e}")
        
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            for qa in bronze_qa_pairs:
                f.write(json.dumps(qa, ensure_ascii=False) + '\n')
        
        print("\n" + "="*70)
        print("Bronze-level Generation Complete")
        print("="*70)
        print(f"Total QA pairs generated: {len(bronze_qa_pairs)}")
        print(f"Output file: {output_path}")
        
        strategy_counts = {}
        for qa in bronze_qa_pairs:
            strategy = qa['strategy']
            strategy_counts[strategy] = strategy_counts.get(strategy, 0) + 1
        
        print("\nBreakdown by strategy:")
        for strategy, count in strategy_counts.items():
            print(f"  {strategy}: {count}")
        
        return str(output_path)


def main():
    generator = BronzeQAGenerator()
    output_file = generator.generate_bronze_dataset(
        output_file="data/test/bronze_qa_v2.jsonl",
        num_samples=1000
    )
    
    print(f"\nBronze dataset saved to: {output_file}")
    print("\nNext step: Run step2_refine_silver.py to refine with LLM")


if __name__ == "__main__":
    main()
