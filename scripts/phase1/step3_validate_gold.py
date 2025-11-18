#!/usr/bin/env python3

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import json
import signal
from typing import List, Dict


class GoldQAValidator:
    
    def __init__(self):
        self.validated_qa = []
        self.output_file = None
        self.interrupted = False
        
        # 注册信号处理器，捕获 Ctrl+C
        signal.signal(signal.SIGINT, self._signal_handler)
    
    def _signal_handler(self, sig, frame):
        """处理 Ctrl+C 中断，保存当前进度"""
        print("\n\n🛑 检测到中断信号 (Ctrl+C)！")
        print("⏳ 正在保存当前进度...")
        self.interrupted = True
        if self.validated_qa and self.output_file:
            self._auto_save(self.validated_qa, self.output_file)
            print(f"✅ 已保存 {len(self.validated_qa)} 个样本到 {self.output_file}")
        print("👋 安全退出。下次运行将从已保存的进度继续。\n")
        sys.exit(0)
        
    def load_silver_dataset(self, silver_file: str) -> List[Dict]:
        print(f"Loading silver dataset from {silver_file}...")
        with open(silver_file, 'r', encoding='utf-8') as f:
            silver_data = [json.loads(line) for line in f]
        print(f"Loaded {len(silver_data)} silver QA pairs")
        return silver_data
    
    def display_qa_pair(self, qa: Dict, index: int, total: int):
        print("\n" + "="*70)
        print(f"QA Pair {index + 1} of {total}")
        print("="*70)
        print(f"\nID: {qa['id']}")
        print(f"Category: {qa['category']}")
        print(f"Difficulty: {qa['difficulty']}")
        print(f"Year: {qa['year']}")
        print(f"\nQUESTION:")
        print(qa['question'])
        print(f"\nANSWER:")
        print(qa['answer'][:300])
        if len(qa['answer']) > 300:
            print("...")
        
        if 'refinement_reason' in qa:
            print(f"\nREFINEMENT REASON:")
            print(qa['refinement_reason'])
        
        print("\n" + "-"*70)
    
    def get_user_decision(self) -> str:
        while True:
            decision = input("\nAction [y=accept / n=reject / e=edit / s=skip / q=quit]: ").lower().strip()
            if decision in ['y', 'n', 'e', 's', 'q']:
                return decision
            print("Invalid input. Please enter y, n, e, s, or q.")
    
    def edit_qa_pair(self, qa: Dict) -> Dict:
        print("\n--- Edit Mode ---")
        print("Press Enter to keep current value, or type new value:")
        
        new_question = input(f"\nQuestion [{qa['question'][:50]}...]: ").strip()
        if new_question:
            qa['question'] = new_question
        
        new_answer = input(f"\nAnswer [{qa['answer'][:50]}...]: ").strip()
        if new_answer:
            qa['answer'] = new_answer
        
        new_difficulty = input(f"\nDifficulty [current: {qa['difficulty']}]: ").strip()
        if new_difficulty and new_difficulty in ['easy', 'medium', 'hard']:
            qa['difficulty'] = new_difficulty
        
        qa['edited'] = True
        print("\nQA pair updated!")
        return qa
    
    def validate_interactive(self, silver_data: List[Dict], target_count: int = 30, 
                            output_file: str = "data/test/gold_qa_v1.jsonl") -> List[Dict]:
        
        self.output_file = output_file  # 保存输出文件路径供信号处理器使用
        
        # 尝试加载已有的进度
        gold_qa = self._load_existing_progress(output_file)
        if gold_qa:
            print(f"\n📂 检测到已有进度文件，已加载 {len(gold_qa)} 个Gold样本")
            print(f"将从第 {len(gold_qa) + 1} 个样本继续验证...\n")
        else:
            gold_qa = []
        
        self.validated_qa = gold_qa  # 同步到实例变量供信号处理器使用
        
        print("\n" + "="*70)
        print("Starting Gold-level Manual Validation")
        print("="*70)
        print(f"\nCurrent progress: {len(gold_qa)}/{target_count}")
        print(f"Target: {target_count} high-quality QA pairs")
        print("\nInstructions:")
        print("  y - Accept this QA pair as gold standard")
        print("  n - Reject this QA pair")
        print("  e - Edit the QA pair before accepting")
        print("  s - Skip for now, review later")
        print("  q - Quit and save progress")
        print("\n⚡ NEW: Press Ctrl+C anytime - progress will be auto-saved!")
        print("Progress auto-saved after each acceptance!")
        print("\n" + "="*70)
        skipped_qa = []
        rejected_count = 0
        
        for i, qa in enumerate(silver_data):
            if len(gold_qa) >= target_count:
                print(f"\nTarget of {target_count} gold QA pairs reached!")
                break
            
            self.display_qa_pair(qa, i, len(silver_data))
            decision = self.get_user_decision()
            
            if decision == 'y':
                qa['validation_status'] = 'accepted'
                qa['gold_id'] = qa['id'].replace('silver_', 'gold_')
                gold_qa.append(qa)
                self.validated_qa = gold_qa  # 更新实例变量
                self._auto_save(gold_qa, output_file)
                print(f"✓ Accepted! ({len(gold_qa)}/{target_count}) [Auto-saved]")
            
            elif decision == 'n':
                qa['validation_status'] = 'rejected'
                rejected_count += 1
                print("✗ Rejected")
            
            elif decision == 'e':
                edited_qa = self.edit_qa_pair(qa)
                edited_qa['validation_status'] = 'edited_accepted'
                edited_qa['gold_id'] = edited_qa['id'].replace('silver_', 'gold_')
                gold_qa.append(edited_qa)
                self.validated_qa = gold_qa  # 更新实例变量
                self._auto_save(gold_qa, output_file)
                print(f"✓ Edited and accepted! ({len(gold_qa)}/{target_count}) [Auto-saved]")
            
            elif decision == 's':
                skipped_qa.append(qa)
                print("⊙ Skipped for later review")
            
            elif decision == 'q':
                print("\n--- Quit requested ---")
                break
        
        if len(gold_qa) < target_count and skipped_qa:
            print(f"\n\nReviewing {len(skipped_qa)} skipped items...")
            for qa in skipped_qa:
                if len(gold_qa) >= target_count:
                    break
                
                self.display_qa_pair(qa, silver_data.index(qa), len(silver_data))
                decision = self.get_user_decision()
                
                if decision == 'y':
                    qa['validation_status'] = 'accepted'
                    qa['gold_id'] = qa['id'].replace('silver_', 'gold_')
                    gold_qa.append(qa)
                    self.validated_qa = gold_qa  # 更新实例变量
                    self._auto_save(gold_qa, output_file)
                    print(f"✓ Accepted! ({len(gold_qa)}/{target_count}) [Auto-saved]")
                
                elif decision == 'e':
                    edited_qa = self.edit_qa_pair(qa)
                    edited_qa['validation_status'] = 'edited_accepted'
                    edited_qa['gold_id'] = edited_qa['id'].replace('silver_', 'gold_')
                    gold_qa.append(edited_qa)
                    self.validated_qa = gold_qa  # 更新实例变量
                    self._auto_save(gold_qa, output_file)
                    print(f"✓ Edited and accepted! ({len(gold_qa)}/{target_count}) [Auto-saved]")
        
        print("\n" + "="*70)
        print("Validation Session Summary")
        print("="*70)
        print(f"Gold QA pairs validated: {len(gold_qa)}")
        print(f"Rejected: {rejected_count}")
        print(f"Skipped: {len(skipped_qa)}")
        
        return gold_qa
    
    def save_gold_dataset(self, gold_qa: List[Dict], output_file: str):
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            for qa in gold_qa:
                f.write(json.dumps(qa, ensure_ascii=False) + '\n')
        
        print(f"\nGold dataset saved to: {output_path}")
        return str(output_path)
    
    def _auto_save(self, gold_qa: List[Dict], output_file: str):
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            for qa in gold_qa:
                f.write(json.dumps(qa, ensure_ascii=False) + '\n')
    
    def _load_existing_progress(self, output_file: str) -> List[Dict]:
        """加载已有的验证进度"""
        output_path = Path(output_file)
        if not output_path.exists():
            return []
        
        try:
            with open(output_path, 'r', encoding='utf-8') as f:
                gold_qa = [json.loads(line) for line in f]
            return gold_qa
        except Exception as e:
            print(f"⚠️  加载进度文件失败: {e}")
            return []


def main():
    validator = GoldQAValidator()
    
    silver_data = validator.load_silver_dataset("data/test/silver_qa_final.jsonl")
    
    gold_qa = validator.validate_interactive(
        silver_data=silver_data,
        target_count=200,
        output_file="data/test/gold_qa_v1.jsonl"
    )
    
    if gold_qa:
        output_file = validator.save_gold_dataset(
            gold_qa=gold_qa,
            output_file="data/test/gold_qa_v2.jsonl"
        )
        
        print("\n" + "="*70)
        print("Gold-level Validation Complete!")
        print("="*70)
        print(f"Total gold QA pairs: {len(gold_qa)}")
        print(f"Output file: {output_file}")
        print("\nNext step: Run step4_evaluate_ragas.py for RAGAs evaluation")
    else:
        print("\nNo QA pairs validated. Exiting.")


if __name__ == "__main__":
    main()
