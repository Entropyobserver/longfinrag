#!/usr/bin/env python3

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import json
import os
import time
from typing import List, Dict
from tqdm import tqdm
import google.generativeai as genai


class SilverQARefiner:
    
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
        self.model = genai.GenerativeModel('gemini-2.0-flash')
        
    def load_bronze_dataset(self, bronze_file: str) -> List[Dict]:
        print(f"Loading bronze dataset from {bronze_file}...")
        with open(bronze_file, 'r', encoding='utf-8') as f:
            bronze_data = [json.loads(line) for line in f]
        print(f"Loaded {len(bronze_data)} bronze QA pairs")
        return bronze_data
    
    def select_diverse_sample(self, bronze_data: List[Dict], num_samples: int = 100) -> List[Dict]:
        
        strategy_buckets = {}
        for qa in bronze_data:
            strategy = qa.get('strategy', 'unknown')
            if strategy not in strategy_buckets:
                strategy_buckets[strategy] = []
            strategy_buckets[strategy].append(qa)
        
        selected = []
        per_strategy = num_samples // len(strategy_buckets)
        
        for strategy, bucket in strategy_buckets.items():
            import random
            sample_size = min(per_strategy, len(bucket))
            selected.extend(random.sample(bucket, sample_size))
        
        while len(selected) < num_samples and len(selected) < len(bronze_data):
            remaining = [qa for qa in bronze_data if qa not in selected]
            if remaining:
                selected.append(random.choice(remaining))
            else:
                break
        
        print(f"Selected {len(selected)} diverse samples from bronze dataset")
        return selected
    
    def create_refinement_prompt(self, bronze_qa: Dict) -> str:
        question = bronze_qa['question']
        answer = bronze_qa['answer']
        
        prompt = f"""You are an expert in oil and gas industry analysis. Refine the following QA pair to create a high-quality evaluation question.

ORIGINAL QUESTION:
{question}

ORIGINAL ANSWER:
{answer}

REQUIREMENTS:
1. Create a clear, concise question that a domain expert would ask
2. Remove unnecessary phrases and redundancy
3. Ensure the question is specific and answerable from the provided context
4. Keep the refined answer factual and directly from the source text
5. The question should be self-contained and professional

OUTPUT FORMAT (JSON):
{{
    "refined_question": "Your refined question here",
    "refined_answer": "Your refined answer here",
    "refinement_reason": "Brief explanation of changes made"
}}

Provide only the JSON output, no additional text."""
        
        return prompt
    
    def refine_single_qa(self, bronze_qa: Dict) -> Dict:
        prompt = self.create_refinement_prompt(bronze_qa)
        
        try:
            response = self.model.generate_content(prompt)
            result_text = response.text.strip()
            
            if result_text.startswith('```json'):
                result_text = result_text.replace('```json', '').replace('```', '').strip()
            
            refined_data = json.loads(result_text)
            
            return {
                'id': bronze_qa['id'].replace('bronze_', 'silver_'),
                'question': refined_data['refined_question'],
                'answer': refined_data['refined_answer'],
                'doc_id': bronze_qa['doc_id'],
                'year': bronze_qa['year'],
                'category': bronze_qa['category'],
                'difficulty': bronze_qa['difficulty'],
                'refinement_reason': refined_data.get('refinement_reason', ''),
                'source': 'gemini_refined',
                'original_question': bronze_qa['question']
            }
        
        except Exception as e:
            print(f"\nError refining QA {bronze_qa['id']}: {e}")
            return None
    
    def refine_to_silver(self, bronze_file: str, output_file: str, num_samples: int = 100):
        
        print("\n" + "="*70)
        print("Starting Silver-level QA Refinement")
        print("="*70)
        
        bronze_data = self.load_bronze_dataset(bronze_file)
        selected_bronze = self.select_diverse_sample(bronze_data, num_samples)
        
        silver_qa_pairs = []
        failed_count = 0
        
        print(f"\nRefining {len(selected_bronze)} QA pairs with Gemini API...")
        for bronze_qa in tqdm(selected_bronze):
            silver_qa = self.refine_single_qa(bronze_qa)
            
            if silver_qa:
                silver_qa_pairs.append(silver_qa)
            else:
                failed_count += 1
            
            time.sleep(4)
        
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            for qa in silver_qa_pairs:
                f.write(json.dumps(qa, ensure_ascii=False) + '\n')
        
        print("\n" + "="*70)
        print("Silver-level Refinement Complete")
        print("="*70)
        print(f"Successfully refined: {len(silver_qa_pairs)}")
        print(f"Failed refinements: {failed_count}")
        print(f"Output file: {output_path}")
        
        return str(output_path)


def main():
    import sys
    
    num_samples = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    output_suffix = sys.argv[2] if len(sys.argv) > 2 else "v1"
    
    refiner = SilverQARefiner()
    output_file = refiner.refine_to_silver(
        bronze_file="data/test/bronze_qa_v1.jsonl",
        output_file=f"data/test/silver_qa_{output_suffix}.jsonl",
        num_samples=num_samples
    )
    
    print(f"\nSilver dataset saved to: {output_file}")
    print("\nNext step: Run step3_validate_gold.py for manual validation")


if __name__ == "__main__":
    main()
