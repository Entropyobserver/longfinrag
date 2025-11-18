#!/usr/bin/env python3
"""
黄金数据集质量分析（本地版本，不需要API）

分析Gold数据集的质量，包括：
1. 问题和答案长度分布
2. 年份、类别、难度分布
3. 答案质量问题检测
4. 问题重复度检查
"""

import json
import numpy as np
from collections import Counter, defaultdict
from pathlib import Path
import re


class LocalGoldQualityAnalyzer:
    
    def __init__(self, gold_file: str):
        self.gold_file = gold_file
        self.data = []
        
    def load_data(self):
        """加载Gold数据集"""
        print(f"📖 Loading Gold dataset: {self.gold_file}")
        with open(self.gold_file, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    self.data.append(json.loads(line))
        print(f"✅ Loaded {len(self.data)} samples\n")
        
    def analyze_length_distribution(self):
        """分析问题和答案的长度分布"""
        print("=" * 80)
        print("📏 LENGTH DISTRIBUTION ANALYSIS")
        print("=" * 80)
        
        question_lengths = [len(item['question'].split()) for item in self.data]
        answer_lengths = [len(item['answer'].split()) for item in self.data]
        
        print("\n📝 Question Length:")
        print(f"  Mean: {np.mean(question_lengths):.1f} words")
        print(f"  Median: {np.median(question_lengths):.1f} words")
        print(f"  Std: {np.std(question_lengths):.1f} words")
        print(f"  Range: {np.min(question_lengths)} - {np.max(question_lengths)} words")
        
        short_q = sum(1 for l in question_lengths if l < 15)
        medium_q = sum(1 for l in question_lengths if 15 <= l < 30)
        long_q = sum(1 for l in question_lengths if l >= 30)
        
        print(f"\n  Distribution:")
        print(f"    Short (<15 words):   {short_q:3d} ({short_q/len(self.data)*100:.1f}%)")
        print(f"    Medium (15-30):      {medium_q:3d} ({medium_q/len(self.data)*100:.1f}%)")
        print(f"    Long (>=30 words):   {long_q:3d} ({long_q/len(self.data)*100:.1f}%)")
        
        print("\n💬 Answer Length:")
        print(f"  Mean: {np.mean(answer_lengths):.1f} words")
        print(f"  Median: {np.median(answer_lengths):.1f} words")
        print(f"  Std: {np.std(answer_lengths):.1f} words")
        print(f"  Range: {np.min(answer_lengths)} - {np.max(answer_lengths)} words")
        
        very_short_a = sum(1 for l in answer_lengths if l < 10)
        short_a = sum(1 for l in answer_lengths if 10 <= l < 20)
        medium_a = sum(1 for l in answer_lengths if 20 <= l < 40)
        long_a = sum(1 for l in answer_lengths if l >= 40)
        
        print(f"\n  Distribution:")
        print(f"    Very short (<10):    {very_short_a:3d} ({very_short_a/len(self.data)*100:.1f}%)")
        print(f"    Short (10-20):       {short_a:3d} ({short_a/len(self.data)*100:.1f}%)")
        print(f"    Medium (20-40):      {medium_a:3d} ({medium_a/len(self.data)*100:.1f}%)")
        print(f"    Long (>=40 words):   {long_a:3d} ({long_a/len(self.data)*100:.1f}%)")
        
        return {
            'question_lengths': question_lengths,
            'answer_lengths': answer_lengths
        }
    
    def analyze_metadata(self):
        """分析元数据分布"""
        print("\n" + "=" * 80)
        print("📊 METADATA DISTRIBUTION")
        print("=" * 80)
        
        years = [item['year'] for item in self.data]
        year_counter = Counter(years)
        
        print("\n📅 Year Distribution:")
        for year in sorted(year_counter.keys()):
            count = year_counter[year]
            bar = "█" * int(count / len(self.data) * 50)
            print(f"  {year}: {count:3d} ({count/len(self.data)*100:5.1f}%) {bar}")
        
        categories = [item.get('category', 'unknown') for item in self.data]
        category_counter = Counter(categories)
        
        print("\n🏷️  Category Distribution:")
        for cat, count in category_counter.most_common():
            print(f"  {cat:20s}: {count:3d} ({count/len(self.data)*100:5.1f}%)")
        
        difficulties = [item.get('difficulty', 'unknown') for item in self.data]
        difficulty_counter = Counter(difficulties)
        
        print("\n🎯 Difficulty Distribution:")
        for diff, count in difficulty_counter.most_common():
            print(f"  {diff:20s}: {count:3d} ({count/len(self.data)*100:5.1f}%)")
        
        return {
            'year': year_counter,
            'category': category_counter,
            'difficulty': difficulty_counter
        }
    
    def detect_answer_issues(self):
        """检测答案质量问题"""
        print("\n" + "=" * 80)
        print("✨ ANSWER QUALITY ANALYSIS")
        print("=" * 80)
        
        issues = defaultdict(list)
        
        for idx, item in enumerate(self.data):
            answer = item['answer']
            question = item['question']
            gold_id = item.get('gold_id', f"sample_{idx}")
            
            # 问题1: 答案只是引用标记 (如 "[3]")
            if re.match(r'^\[\d+\]$', answer.strip()):
                issues['only_reference'].append({
                    'gold_id': gold_id,
                    'answer': answer,
                    'question': question[:100]
                })
            
            # 问题2: 答案太短但问题复杂
            if len(answer.split()) < 5 and len(question.split()) > 20:
                issues['short_answer_complex_q'].append({
                    'gold_id': gold_id,
                    'answer_len': len(answer.split()),
                    'question_len': len(question.split()),
                    'answer': answer,
                    'question': question[:100]
                })
            
            # 问题3: 答案不完整（长但没有句号）
            if not answer.strip().endswith('.') and len(answer.split()) > 10:
                issues['incomplete_sentence'].append({
                    'gold_id': gold_id,
                    'answer': answer[:100],
                    'question': question[:100]
                })
            
            # 问题4: 问题和答案高度重叠
            question_words = set(question.lower().split())
            answer_words = set(answer.lower().split())
            overlap = len(question_words & answer_words) / max(len(answer_words), 1)
            if overlap > 0.7 and len(answer.split()) > 10:
                issues['high_overlap'].append({
                    'gold_id': gold_id,
                    'overlap': f"{overlap:.2f}",
                    'answer': answer[:80],
                    'question': question[:80]
                })
            
            # 问题5: 答案极短（<5词）
            if len(answer.split()) < 5:
                issues['very_short_answer'].append({
                    'gold_id': gold_id,
                    'answer_len': len(answer.split()),
                    'answer': answer,
                    'question': question[:100]
                })
        
        print("\n🔍 Detected Issues:")
        print(f"  Only references (e.g., '[3]'):          {len(issues['only_reference']):3d}")
        print(f"  Short answers for complex questions:    {len(issues['short_answer_complex_q']):3d}")
        print(f"  Incomplete sentences (no period):       {len(issues['incomplete_sentence']):3d}")
        print(f"  High Q-A word overlap (>70%):           {len(issues['high_overlap']):3d}")
        print(f"  Very short answers (<5 words):          {len(issues['very_short_answer']):3d}")
        
        # 显示示例
        if issues['only_reference']:
            print("\n  ⚠️  Example: Answer is only reference")
            for ex in issues['only_reference'][:2]:
                print(f"    [{ex['gold_id']}]")
                print(f"    Q: {ex['question']}...")
                print(f"    A: {ex['answer']}\n")
        
        if issues['short_answer_complex_q']:
            print("\n  ⚠️  Example: Short answer for complex question")
            for ex in issues['short_answer_complex_q'][:2]:
                print(f"    [{ex['gold_id']}] Q={ex['question_len']}w, A={ex['answer_len']}w")
                print(f"    Q: {ex['question']}...")
                print(f"    A: {ex['answer']}\n")
        
        if issues['very_short_answer']:
            print("\n  ⚠️  Example: Very short answers")
            for ex in issues['very_short_answer'][:3]:
                print(f"    [{ex['gold_id']}] {ex['answer_len']} words: \"{ex['answer']}\"")
        
        return issues
    
    def check_duplicates(self):
        """检查重复问题"""
        print("\n" + "=" * 80)
        print("🔄 DUPLICATE DETECTION")
        print("=" * 80)
        
        questions = [item['question'].lower() for item in self.data]
        
        # 完全重复
        duplicate_count = len(questions) - len(set(questions))
        print(f"\n  Exact duplicate questions: {duplicate_count}")
        
        if duplicate_count > 0:
            question_counts = Counter(questions)
            print("\n  Duplicated questions:")
            for q, count in question_counts.most_common(10):
                if count > 1:
                    print(f"    [{count}x] {q[:80]}...")
        
        # 前缀相似
        question_prefixes = [' '.join(q.split()[:10]) for q in questions]
        prefix_counts = Counter(question_prefixes)
        similar = sum(1 for count in prefix_counts.values() if count > 1)
        
        print(f"\n  Questions with same first 10 words: {similar}")
        
        return {
            'exact_duplicates': duplicate_count,
            'prefix_similarity': similar
        }
    
    def generate_summary(self):
        """生成完整分析报告"""
        print("\n" + "=" * 80)
        print("🔬 GOLD DATASET QUALITY ANALYSIS")
        print("=" * 80)
        
        self.load_data()
        
        length_stats = self.analyze_length_distribution()
        metadata_stats = self.analyze_metadata()
        issues = self.detect_answer_issues()
        dup_stats = self.check_duplicates()
        
        # 计算总问题数
        total_issues = sum(len(v) for v in issues.values()) + dup_stats['exact_duplicates']
        issue_rate = total_issues / len(self.data) * 100
        
        print("\n" + "=" * 80)
        print("🎯 OVERALL ASSESSMENT")
        print("=" * 80)
        
        print(f"\n  Total samples: {len(self.data)}")
        print(f"  Total issues detected: {total_issues}")
        print(f"  Issue rate: {issue_rate:.1f}%")
        
        if issue_rate < 10:
            rating = "🌟 EXCELLENT"
            color = "\033[92m"
        elif issue_rate < 20:
            rating = "✅ GOOD"
            color = "\033[92m"
        elif issue_rate < 35:
            rating = "⚠️  FAIR"
            color = "\033[93m"
        else:
            rating = "❌ NEEDS IMPROVEMENT"
            color = "\033[91m"
        
        print(f"\n  Quality Rating: {color}{rating}\033[0m")
        
        # 针对性建议
        print("\n  💡 Recommendations:")
        
        if len(issues['very_short_answer']) > len(self.data) * 0.15:
            print(f"    • {len(issues['very_short_answer'])} answers are very short (<5 words)")
            print("      → Consider expanding short answers to be more informative")
        
        if len(issues['short_answer_complex_q']) > 10:
            print(f"    • {len(issues['short_answer_complex_q'])} complex questions have short answers")
            print("      → Review if these answers are truly complete")
        
        if len(issues['incomplete_sentence']) > 20:
            print(f"    • {len(issues['incomplete_sentence'])} answers lack proper punctuation")
            print("      → Add periods to complete sentences")
        
        if dup_stats['exact_duplicates'] > 0:
            print(f"    • {dup_stats['exact_duplicates']} duplicate questions found")
            print("      → Remove or merge duplicates")
        
        # 与Llama评估对比
        print("\n  📊 Comparison with Llama Evaluation Results:")
        print("    • Your Gold answers (reference): high quality expected")
        print("    • Llama predictions: ROUGE-L 0.30, BLEU-4 0.14")
        print("    • 66% of samples scored ROUGE-1 < 0.2")
        print()
        print("  🤔 Is the problem with Gold or with Llama?")
        if issue_rate > 30:
            print("    → Gold dataset has quality issues → both need improvement")
        else:
            print("    → Gold dataset seems OK → mainly Llama prediction quality issue")
            print("    → Llama may need: better prompting, fine-tuning, or more context")
        
        # 保存报告
        output_dir = Path("results/phase1_quality_check")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        report = {
            'total_samples': len(self.data),
            'length_statistics': {
                'question_mean': float(np.mean(length_stats['question_lengths'])),
                'question_median': float(np.median(length_stats['question_lengths'])),
                'answer_mean': float(np.mean(length_stats['answer_lengths'])),
                'answer_median': float(np.median(length_stats['answer_lengths'])),
            },
            'metadata': {
                'years': dict(metadata_stats['year']),
                'categories': dict(metadata_stats['category']),
                'difficulties': dict(metadata_stats['difficulty']),
            },
            'quality_issues': {
                'only_reference': len(issues['only_reference']),
                'short_answer_complex_q': len(issues['short_answer_complex_q']),
                'incomplete_sentence': len(issues['incomplete_sentence']),
                'high_overlap': len(issues['high_overlap']),
                'very_short_answer': len(issues['very_short_answer']),
                'exact_duplicates': dup_stats['exact_duplicates'],
            },
            'assessment': {
                'total_issues': total_issues,
                'issue_rate': issue_rate,
                'rating': rating
            }
        }
        
        report_file = output_dir / "gold_quality_report.json"
        with open(report_file, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        # 保存问题样本
        if any(issues.values()):
            issues_file = output_dir / "problematic_samples.jsonl"
            with open(issues_file, 'w', encoding='utf-8') as f:
                for issue_type, issue_list in issues.items():
                    for issue in issue_list:
                        issue['issue_type'] = issue_type
                        f.write(json.dumps(issue, ensure_ascii=False) + '\n')
            print(f"\n  💾 Problematic samples: {issues_file}")
        
        print(f"  💾 Quality report: {report_file}")
        print("\n" + "=" * 80)


if __name__ == "__main__":
    gold_file = "data/test/gold_qa_v1.jsonl"
    
    analyzer = LocalGoldQualityAnalyzer(gold_file)
    analyzer.generate_summary()
