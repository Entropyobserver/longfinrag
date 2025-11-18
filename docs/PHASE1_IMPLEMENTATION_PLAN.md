# 🚀 第一阶段实施方案 - 详细代码与步骤

**日期**: 2025-11-08  
**目标**: 从0到1，获得第一个有意义的RAGAs评估分数  
**时间**: 本周内完成（3-4天）

---

## 📋 总览

### 第一阶段的4个步骤

```
Step 1: Bronze级生成
└─> 1000个自动生成的问答对

Step 2: Silver级精炼  
└─> LLM精炼为100个高质量候选

Step 3: Gold级验证
└─> 人工筛选出20-30个黄金标准

Step 4: RAGAs评估
└─> 获得第一个基准分数
```

---

## 📂 文件结构

执行后将创建这些新文件：

```
oil_rag_dra/
├── scripts/
│   ├── step1_generate_bronze.py      # ✅ 新建：Bronze级生成
│   ├── step2_refine_silver.py        # ✅ 新建：Silver级精炼
│   ├── step3_validate_gold.py        # ✅ 新建：Gold级验证界面
│   └── step4_evaluate_ragas.py       # ✅ 新建：RAGAs评估
│
├── data/
│   └── test/
│       ├── bronze_qa_v1.jsonl        # Bronze级数据
│       ├── silver_qa_v1.jsonl        # Silver级数据
│       └── gold_en_v1.jsonl          # Gold级数据（最终）
│
└── evaluation_results/
    └── phase1_baseline_report.json   # 评估报告
```

---

## 📝 Step 1: Bronze级生成

### 代码：`scripts/step1_generate_bronze.py`

```python
#!/usr/bin/env python3
"""
Step 1: Bronze级问答对生成
自动从文档中提取1000个初步问答对
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import json
import random
from typing import List, Dict
from tqdm import tqdm


class BronzeQAGenerator:
    """Bronze级（青铜级）问答对生成器"""
    
    def __init__(self, chunks_file: str = "data/index/en_chunks.jsonl"):
        self.chunks_file = chunks_file
        self.chunks = []
        
    def load_chunks(self):
        """加载文档块"""
        print(f"Loading chunks from {self.chunks_file}...")
        with open(self.chunks_file, 'r', encoding='utf-8') as f:
            self.chunks = [json.loads(line) for line in f]
        print(f"Loaded {len(self.chunks)} chunks")
        
    def filter_suitable_chunks(self) -> List[Dict]:
        """筛选适合生成问题的文档块"""
        suitable = []
        for chunk in self.chunks:
            # 筛选条件
            word_count = chunk.get('word_count', 0)
            text = chunk.get('text', '')
            
            # 50-300词之间的文档
            if 50 <= word_count <= 300:
                # 包含数字或专有名词的优先
                if chunk.get('numbers') or any(c.isupper() for c in text):
                    suitable.append(chunk)
        
        print(f"Found {len(suitable)} suitable chunks for QA generation")
        return suitable
    
    def generate_fact_based_qa(self, chunk: Dict) -> Dict:
        """策略1: 基于事实的问题（包含数字、日期、专有名词）"""
        text = chunk['text']
        chunk_id = chunk['id']
        year = chunk.get('year', 2020)
        
        # 提取数字
        numbers = chunk.get('numbers', [])
        
        # 提取可能的主题
        sentences = text.split('.')
        first_sentence = sentences[0].strip() if sentences else text[:100]
        
        # 生成问题
        if numbers:
            question = f"What numerical data or statistics are reported in the {year} document regarding the content: '{first_sentence[:80]}'?"
        else:
            question = f"What information does the {year} report provide about: '{first_sentence[:80]}'?"
        
        return {
            'id': f'bronze_{chunk_id}',
            'question': question,
            'answer': text[:300],  # 前300字符作为答案
            'doc_id': chunk_id,
            'year': year,
            'category': 'fact_based',
            'difficulty': 'medium',
            'generation_strategy': 'fact_based'
        }
    
    def generate_localization_qa(self, chunk: Dict) -> Dict:
        """策略2: 基于定位的问题（找到特定内容）"""
        text = chunk['text']
        chunk_id = chunk['id']
        year = chunk.get('year', 2020)
        section = chunk.get('section', 'general')
        
        # 提取关键词
        words = text.split()
        if len(words) >= 5:
            key_phrase = ' '.join(words[:5])
        else:
            key_phrase = text[:50]
        
        question = f"In the {section} section of the {year} report, what details are provided about '{key_phrase}'?"
        
        return {
            'id': f'bronze_{chunk_id}',
            'question': question,
            'answer': text[:300],
            'doc_id': chunk_id,
            'year': year,
            'category': 'localization',
            'difficulty': 'easy',
            'generation_strategy': 'localization'
        }
    
    def generate_summary_qa(self, chunk: Dict) -> Dict:
        """策略3: 基于总结的问题"""
        text = chunk['text']
        chunk_id = chunk['id']
        year = chunk.get('year', 2020)
        section = chunk.get('section_normalized', 'operations')
        
        question = f"What are the key points discussed in the {section} section of the {year} annual report?"
        
        return {
            'id': f'bronze_{chunk_id}',
            'question': question,
            'answer': text[:300],
            'doc_id': chunk_id,
            'year': year,
            'category': 'summary',
            'difficulty': 'hard',
            'generation_strategy': 'summary'
        }
    
    def generate_bronze_dataset(self, 
                               output_file: str = "data/test/bronze_qa_v1.jsonl",
                               num_samples: int = 1000) -> str:
        """生成Bronze级数据集"""
        
        print("\n" + "="*60)
        print("Starting Bronze-level QA Generation")
        print("="*60)
        
        # 1. 加载文档
        self.load_chunks()
        
        # 2. 筛选合适的文档
        suitable_chunks = self.filter_suitable_chunks()
        
        # 3. 随机采样
        if len(suitable_chunks) > num_samples:
            sampled_chunks = random.sample(suitable_chunks, num_samples)
        else:
            sampled_chunks = suitable_chunks
            print(f"⚠️ Only {len(sampled_chunks)} suitable chunks available")
        
        # 4. 生成问答对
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
        
        # 5. 保存结果
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            for qa in bronze_qa_pairs:
                f.write(json.dumps(qa, ensure_ascii=False) + '\n')
        
        # 6. 统计信息
        print("\n" + "="*60)
        print("Bronze-level Generation Complete!")
        print("="*60)
        print(f"Total QA pairs generated: {len(bronze_qa_pairs)}")
        print(f"Output file: {output_path}")
        
        # 按策略统计
        strategy_counts = {}
        for qa in bronze_qa_pairs:
            strategy = qa['generation_strategy']
            strategy_counts[strategy] = strategy_counts.get(strategy, 0) + 1
        
        print("\nBreakdown by strategy:")
        for strategy, count in strategy_counts.items():
            print(f"  {strategy}: {count}")
        
        return str(output_path)


def main():
    generator = BronzeQAGenerator()
    output_file = generator.generate_bronze_dataset(
        output_file="data/test/bronze_qa_v1.jsonl",
        num_samples=1000
    )
    
    print(f"\n✅ Bronze dataset saved to: {output_file}")
    print("\n📝 Next step: Run step2_refine_silver.py to refine with LLM")


if __name__ == "__main__":
    main()
```

---

## 🤖 Step 2: Silver级精炼

### 代码：`scripts/step2_refine_silver.py`

```python
#!/usr/bin/env python3
"""
Step 2: Silver级问答对精炼
使用LLM将Bronze级问答对精炼为自然、专业的问题
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import json
import os
from typing import List, Dict
from tqdm import tqdm
import time

# 使用Google Gemini API
try:
    import google.generativeai as genai
except ImportError:
    print("⚠️ google-generativeai not installed")
    print("Run: pip install google-generativeai")
    sys.exit(1)


class SilverQARefiner:
    """Silver级（白银级）问答对精炼器"""
    
    def __init__(self, api_key: str = None):
        # 从.env文件或环境变量获取API密钥
        if api_key is None:
            api_key = os.getenv('GOOGLE_API_KEY')
        
        if not api_key:
            raise ValueError("GOOGLE_API_KEY not found in environment")
        
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel('gemini-pro')
        
        print("✅ Gemini API configured")
    
    def create_refinement_prompt(self, bronze_qa: Dict) -> str:
        """创建精炼提示词"""
        
        prompt = f"""You are an expert in creating high-quality question-answer pairs for evaluating RAG systems in the oil & gas domain.

**Task**: Refine the following Bronze-level QA pair into a Silver-level professional QA pair.

**Bronze-level Input**:
Question: {bronze_qa['question']}
Answer snippet: {bronze_qa['answer'][:200]}...
Document ID: {bronze_qa['doc_id']}
Year: {bronze_qa['year']}
Category: {bronze_qa['category']}

**Requirements**:
1. Create a natural, clear question that a domain expert might ask
2. The question should be specific and answerable from the given context
3. Extract a concise, accurate answer (1-3 sentences) from the answer snippet
4. Ensure the question tests factual understanding or retrieval capability
5. Use professional oil & gas terminology when appropriate

**Output Format** (JSON):
{{
  "refined_question": "Your refined question here",
  "refined_answer": "Your refined answer here (1-3 sentences)",
  "reasoning": "Brief explanation of your refinement"
}}

Provide only the JSON output, no additional text.
"""
        return prompt
    
    def refine_single_qa(self, bronze_qa: Dict) -> Dict:
        """精炼单个问答对"""
        
        prompt = self.create_refinement_prompt(bronze_qa)
        
        try:
            response = self.model.generate_content(prompt)
            result_text = response.text.strip()
            
            # 提取JSON
            if '```json' in result_text:
                result_text = result_text.split('```json')[1].split('```')[0]
            elif '```' in result_text:
                result_text = result_text.split('```')[1].split('```')[0]
            
            result = json.loads(result_text)
            
            # 构建Silver级QA
            silver_qa = {
                'id': bronze_qa['id'].replace('bronze', 'silver'),
                'question': result['refined_question'],
                'answer': result['refined_answer'],
                'doc_id': bronze_qa['doc_id'],
                'year': bronze_qa['year'],
                'category': bronze_qa['category'],
                'difficulty': bronze_qa['difficulty'],
                'refinement_reasoning': result.get('reasoning', ''),
                'original_question': bronze_qa['question']
            }
            
            return silver_qa
            
        except Exception as e:
            print(f"Error refining QA {bronze_qa['id']}: {e}")
            return None
    
    def refine_bronze_dataset(self,
                             bronze_file: str = "data/test/bronze_qa_v1.jsonl",
                             output_file: str = "data/test/silver_qa_v1.jsonl",
                             max_samples: int = 100,
                             batch_delay: float = 1.0):
        """精炼Bronze数据集"""
        
        print("\n" + "="*60)
        print("Starting Silver-level QA Refinement")
        print("="*60)
        
        # 1. 加载Bronze数据
        print(f"\nLoading Bronze dataset from {bronze_file}...")
        bronze_qa_pairs = []
        with open(bronze_file, 'r', encoding='utf-8') as f:
            for line in f:
                bronze_qa_pairs.append(json.loads(line))
        
        print(f"Loaded {len(bronze_qa_pairs)} Bronze QA pairs")
        
        # 2. 限制数量（避免API成本过高）
        if len(bronze_qa_pairs) > max_samples:
            print(f"Sampling {max_samples} from {len(bronze_qa_pairs)} Bronze pairs")
            import random
            bronze_qa_pairs = random.sample(bronze_qa_pairs, max_samples)
        
        # 3. 使用LLM精炼
        silver_qa_pairs = []
        print(f"\nRefining {len(bronze_qa_pairs)} QA pairs with LLM...")
        
        for bronze_qa in tqdm(bronze_qa_pairs):
            silver_qa = self.refine_single_qa(bronze_qa)
            
            if silver_qa:
                silver_qa_pairs.append(silver_qa)
            
            # API限流
            time.sleep(batch_delay)
        
        # 4. 保存结果
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            for qa in silver_qa_pairs:
                f.write(json.dumps(qa, ensure_ascii=False) + '\n')
        
        # 5. 统计信息
        print("\n" + "="*60)
        print("Silver-level Refinement Complete!")
        print("="*60)
        print(f"Input Bronze pairs: {len(bronze_qa_pairs)}")
        print(f"Output Silver pairs: {len(silver_qa_pairs)}")
        print(f"Success rate: {len(silver_qa_pairs)/len(bronze_qa_pairs)*100:.1f}%")
        print(f"Output file: {output_path}")
        
        return str(output_path)


def main():
    refiner = SilverQARefiner()
    
    output_file = refiner.refine_bronze_dataset(
        bronze_file="data/test/bronze_qa_v1.jsonl",
        output_file="data/test/silver_qa_v1.jsonl",
        max_samples=100,  # 先精炼100个
        batch_delay=1.0   # API限流
    )
    
    print(f"\n✅ Silver dataset saved to: {output_file}")
    print("\n📝 Next step: Run step3_validate_gold.py for manual validation")


if __name__ == "__main__":
    main()
```

---

## 👤 Step 3: Gold级验证

### 代码：`scripts/step3_validate_gold.py`

```python
#!/usr/bin/env python3
"""
Step 3: Gold级问答对验证
提供简单的命令行界面，供人工验证Silver级数据
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import json
from typing import List, Dict


class GoldQAValidator:
    """Gold级（黄金级）问答对验证器"""
    
    def __init__(self, silver_file: str = "data/test/silver_qa_v1.jsonl"):
        self.silver_file = silver_file
        self.silver_qa_pairs = []
        self.gold_qa_pairs = []
        
    def load_silver_data(self):
        """加载Silver数据"""
        print(f"Loading Silver dataset from {self.silver_file}...")
        with open(self.silver_file, 'r', encoding='utf-8') as f:
            self.silver_qa_pairs = [json.loads(line) for line in f]
        print(f"Loaded {len(self.silver_qa_pairs)} Silver QA pairs")
    
    def display_qa(self, qa: Dict, index: int, total: int):
        """显示问答对"""
        print("\n" + "="*80)
        print(f"QA Pair {index}/{total}")
        print("="*80)
        print(f"\n📋 ID: {qa['id']}")
        print(f"📅 Year: {qa['year']}")
        print(f"🏷️  Category: {qa['category']}")
        print(f"⚡ Difficulty: {qa['difficulty']}")
        print(f"\n❓ QUESTION:")
        print(f"   {qa['question']}")
        print(f"\n✅ ANSWER:")
        print(f"   {qa['answer']}")
        print(f"\n📄 Document ID: {qa['doc_id']}")
        
        if 'original_question' in qa:
            print(f"\n🔄 Original (Bronze): {qa['original_question'][:100]}...")
    
    def validate_interactive(self, target_gold_count: int = 30):
        """交互式验证"""
        
        print("\n" + "="*80)
        print("Gold-level QA Validation")
        print("="*80)
        print(f"\nTarget: Select {target_gold_count} high-quality QA pairs")
        print("\nCommands:")
        print("  ✅ 'y' or 'yes'  - Accept this QA pair")
        print("  ❌ 'n' or 'no'   - Reject this QA pair")
        print("  ✏️  'e' or 'edit' - Edit question/answer")
        print("  ⏭️  's' or 'skip' - Skip for now")
        print("  🛑 'q' or 'quit' - Quit validation")
        print("\n" + "="*80)
        
        for i, qa in enumerate(self.silver_qa_pairs, 1):
            if len(self.gold_qa_pairs) >= target_gold_count:
                print(f"\n🎉 Target reached! {len(self.gold_qa_pairs)} Gold QA pairs collected.")
                break
            
            self.display_qa(qa, i, len(self.silver_qa_pairs))
            
            while True:
                choice = input(f"\n👉 Decision [y/n/e/s/q]: ").strip().lower()
                
                if choice in ['y', 'yes']:
                    # Accept as Gold
                    gold_qa = qa.copy()
                    gold_qa['id'] = qa['id'].replace('silver', 'gold')
                    gold_qa['validation_status'] = 'accepted'
                    self.gold_qa_pairs.append(gold_qa)
                    print(f"✅ Added to Gold dataset ({len(self.gold_qa_pairs)}/{target_gold_count})")
                    break
                
                elif choice in ['n', 'no']:
                    print("❌ Rejected")
                    break
                
                elif choice in ['e', 'edit']:
                    print("\n📝 Edit mode:")
                    new_question = input(f"New question (Enter to keep): ").strip()
                    new_answer = input(f"New answer (Enter to keep): ").strip()
                    
                    gold_qa = qa.copy()
                    if new_question:
                        gold_qa['question'] = new_question
                    if new_answer:
                        gold_qa['answer'] = new_answer
                    
                    gold_qa['id'] = qa['id'].replace('silver', 'gold')
                    gold_qa['validation_status'] = 'edited'
                    self.gold_qa_pairs.append(gold_qa)
                    print(f"✅ Edited and added to Gold dataset ({len(self.gold_qa_pairs)}/{target_gold_count})")
                    break
                
                elif choice in ['s', 'skip']:
                    print("⏭️  Skipped")
                    break
                
                elif choice in ['q', 'quit']:
                    print("\n🛑 Validation stopped by user")
                    return self.save_gold_data()
                
                else:
                    print("⚠️ Invalid choice. Please enter y/n/e/s/q")
        
        return self.save_gold_data()
    
    def save_gold_data(self, output_file: str = "data/test/gold_en_v1.jsonl"):
        """保存Gold数据"""
        
        if not self.gold_qa_pairs:
            print("\n⚠️ No Gold QA pairs to save")
            return None
        
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            for qa in self.gold_qa_pairs:
                f.write(json.dumps(qa, ensure_ascii=False) + '\n')
        
        print("\n" + "="*80)
        print("Gold-level Validation Complete!")
        print("="*80)
        print(f"Total Gold QA pairs: {len(self.gold_qa_pairs)}")
        print(f"Output file: {output_path}")
        
        # 统计
        categories = {}
        for qa in self.gold_qa_pairs:
            cat = qa['category']
            categories[cat] = categories.get(cat, 0) + 1
        
        print("\nBreakdown by category:")
        for cat, count in categories.items():
            print(f"  {cat}: {count}")
        
        return str(output_path)


def main():
    validator = GoldQAValidator(silver_file="data/test/silver_qa_v1.jsonl")
    validator.load_silver_data()
    
    output_file = validator.validate_interactive(target_gold_count=30)
    
    if output_file:
        print(f"\n✅ Gold dataset saved to: {output_file}")
        print("\n📝 Next step: Run step4_evaluate_ragas.py for RAGAs evaluation")


if __name__ == "__main__":
    main()
```

---

## 📊 Step 4: RAGAs评估

### 代码：`scripts/step4_evaluate_ragas.py`

```python
#!/usr/bin/env python3
"""
Step 4: RAGAs评估
使用RAGAs框架评估Gold级数据集上的RAG系统性能
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import json
from typing import List, Dict
from tqdm import tqdm

# 导入RAG系统组件
from oil_rag.core.system_builder import get_retriever

# RAGAs导入
try:
    from ragas import evaluate
    from ragas.metrics import (
        faithfulness,
        answer_relevancy,
        context_recall,
        answer_correctness
    )
    from datasets import Dataset
except ImportError:
    print("⚠️ RAGAs not installed")
    print("Run: pip install ragas datasets")
    sys.exit(1)


class RAGAsEvaluator:
    """RAGAs评估器"""
    
    def __init__(self, gold_file: str = "data/test/gold_en_v1.jsonl"):
        self.gold_file = gold_file
        self.gold_qa_pairs = []
        self.retriever = None
        
    def load_gold_data(self):
        """加载Gold数据"""
        print(f"Loading Gold dataset from {self.gold_file}...")
        with open(self.gold_file, 'r', encoding='utf-8') as f:
            self.gold_qa_pairs = [json.loads(line) for line in f]
        print(f"Loaded {len(self.gold_qa_pairs)} Gold QA pairs")
    
    def initialize_retriever(self):
        """初始化检索器"""
        print("Initializing retriever...")
        self.retriever = get_retriever(mode="hybrid", use_reranker=True)
        print("✅ Retriever ready")
    
    def run_rag_pipeline(self, question: str, k: int = 5) -> Dict:
        """运行RAG管道"""
        # 1. 检索
        documents, scores = self.retriever.retrieve(question, k=k)
        
        # 2. 提取上下文
        contexts = [doc.get('text', '') for doc in documents]
        
        # 3. 简单生成（这里用检索到的第一个文档作为答案）
        # TODO: 如果有生成器，在这里调用
        answer = contexts[0] if contexts else "No relevant information found."
        
        return {
            'contexts': contexts,
            'answer': answer,
            'retrieved_docs': documents,
            'scores': scores
        }
    
    def prepare_ragas_dataset(self) -> Dataset:
        """准备RAGAs评估数据集"""
        
        print("\nRunning RAG pipeline on Gold questions...")
        
        evaluation_data = {
            'question': [],
            'ground_truth': [],
            'contexts': [],
            'answer': []
        }
        
        for qa in tqdm(self.gold_qa_pairs):
            question = qa['question']
            ground_truth = qa['answer']
            
            # 运行RAG
            rag_result = self.run_rag_pipeline(question, k=5)
            
            evaluation_data['question'].append(question)
            evaluation_data['ground_truth'].append(ground_truth)
            evaluation_data['contexts'].append(rag_result['contexts'])
            evaluation_data['answer'].append(rag_result['answer'])
        
        # 转换为Dataset
        dataset = Dataset.from_dict(evaluation_data)
        return dataset
    
    def evaluate_with_ragas(self, output_file: str = "evaluation_results/phase1_baseline_report.json"):
        """使用RAGAs评估"""
        
        print("\n" + "="*80)
        print("Starting RAGAs Evaluation")
        print("="*80)
        
        # 1. 加载数据
        self.load_gold_data()
        
        # 2. 初始化检索器
        self.initialize_retriever()
        
        # 3. 准备数据集
        dataset = self.prepare_ragas_dataset()
        
        # 4. 运行RAGAs评估
        print("\nRunning RAGAs metrics...")
        print("This may take several minutes...")
        
        result = evaluate(
            dataset,
            metrics=[
                faithfulness,
                answer_relevancy,
                context_recall,
                answer_correctness
            ]
        )
        
        # 5. 保存结果
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        report = {
            'num_samples': len(self.gold_qa_pairs),
            'metrics': {
                'faithfulness': float(result['faithfulness']),
                'answer_relevancy': float(result['answer_relevancy']),
                'context_recall': float(result['context_recall']),
                'answer_correctness': float(result['answer_correctness'])
            },
            'gold_file': self.gold_file,
            'evaluation_date': str(Path(__file__).stat().st_mtime)
        }
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        # 6. 打印结果
        print("\n" + "="*80)
        print("RAGAs Evaluation Complete!")
        print("="*80)
        print(f"\n📊 Results (on {len(self.gold_qa_pairs)} Gold QA pairs):")
        print(f"  Faithfulness:       {report['metrics']['faithfulness']:.3f}")
        print(f"  Answer Correctness: {report['metrics']['answer_correctness']:.3f}")
        print(f"  Answer Relevancy:   {report['metrics']['answer_relevancy']:.3f}")
        print(f"  Context Recall:     {report['metrics']['context_recall']:.3f}")
        print(f"\n📄 Report saved to: {output_path}")
        
        return report


def main():
    evaluator = RAGAsEvaluator(gold_file="data/test/gold_en_v1.jsonl")
    report = evaluator.evaluate_with_ragas(
        output_file="evaluation_results/phase1_baseline_report.json"
    )
    
    print("\n🎉 Phase 1 Complete!")
    print("You now have your first baseline RAGAs score!")


if __name__ == "__main__":
    main()
```

---

## 🚀 执行顺序

### 完整执行流程

```bash
# 进入项目目录
cd /mnt/d/J/Desktop/language_technology/course/projects_AI/oil_rag_dra

# Step 1: 生成Bronze级数据（自动，5分钟）
python scripts/step1_generate_bronze.py

# Step 2: LLM精炼为Silver级（半自动，30分钟）
python scripts/step2_refine_silver.py

# Step 3: 人工验证为Gold级（人工，1-2小时）
python scripts/step3_validate_gold.py

# Step 4: RAGAs评估（自动，10-20分钟）
python scripts/step4_evaluate_ragas.py
```

---

## 📊 预期输出

### 最终你会得到

1. **数据文件**:
   - `bronze_qa_v1.jsonl` - 1000个自动生成的问答对
   - `silver_qa_v1.jsonl` - 100个LLM精炼的问答对
   - `gold_en_v1.jsonl` - 20-30个人工验证的黄金标准

2. **评估报告**:
   - `phase1_baseline_report.json` - RAGAs评估结果
   
3. **基准分数**:
   - Faithfulness: 0.XX
   - Answer Correctness: 0.XX
   - Answer Relevancy: 0.XX
   - Context Recall: 0.XX

---

## ⏱️ 时间估算

| 步骤 | 时间 | 类型 |
|------|------|------|
| Step 1: Bronze生成 | 5分钟 | 自动 |
| Step 2: Silver精炼 | 30分钟 | 半自动（API调用）|
| Step 3: Gold验证 | 1-2小时 | 人工 |
| Step 4: RAGAs评估 | 10-20分钟 | 自动 |
| **总计** | **2-3小时** | - |

---

## 💰 成本估算

### API调用成本

- **Gemini Pro API**: 
  - 100次调用（Step 2）
  - 预计成本: $0.50 - $1.00

- **RAGAs评估**: 
  - 使用GPT-4作为评判（如果配置）
  - 30个样本 × 4个指标
  - 预计成本: $2.00 - $5.00

**总成本**: 约 $3 - $6

---

## ✅ 检查清单

完成第一阶段前，确保：

- [ ] Google API Key 已配置在 `.env`
- [ ] `data/index/en_chunks.jsonl` 存在
- [ ] Python环境已安装所需包：
  ```bash
  pip install google-generativeai ragas datasets tqdm
  ```
- [ ] 有1-2小时时间用于人工验证

---

## 🎯 成功标准

第一阶段成功的标志：

1. ✅ 获得了20-30个高质量Gold级QA对
2. ✅ RAGAs评估成功运行
3. ✅ 得到4个非零的基准分数
4. ✅ 报告保存在 `evaluation_results/`

只要达到这4点，就可以进入第二阶段！

---

## 📝 下一步

完成第一阶段后：

1. 查看 `phase1_baseline_report.json`
2. 分析哪个指标最低
3. 准备第二阶段的双语扩展

---

**准备好了吗？告诉我，我们开始执行！** 🚀
