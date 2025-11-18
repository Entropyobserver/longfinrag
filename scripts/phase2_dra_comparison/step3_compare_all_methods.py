#!/usr/bin/env python3
"""
DRA对比实验 - Step 3: 对比所有方法

对比Fixed r=8, r=16, r=32和DRA Adaptive的性能

使用方法:
    python step3_compare_all_methods.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import json
import numpy as np
import pandas as pd
from typing import Dict, List
import matplotlib.pyplot as plt
import seaborn as sns


class MethodComparator:
    
    def __init__(self, results_dir: str = "results/phase2_dra_comparison"):
        self.results_dir = Path(results_dir)
        self.methods = {}
        
        print(f"\n{'='*80}")
        print("DRA Comparison Analysis")
        print(f"{'='*80}\n")
        
    def load_all_results(self):
        """加载所有方法的结果"""
        print("Loading results...")
        
        # 固定秩值结果
        for rank in [8, 16, 32]:
            metrics_file = self.results_dir / f"fixed_rank_{rank}_metrics.json"
            if metrics_file.exists():
                with open(metrics_file) as f:
                    data = json.load(f)
                    self.methods[f'Fixed r={rank}'] = data
                    print(f"  ✓ Loaded Fixed r={rank}")
            else:
                print(f"  ⚠️  Missing: {metrics_file}")
        
        # DRA自适应结果
        dra_file = self.results_dir / "dra_adaptive_metrics.json"
        if dra_file.exists():
            with open(dra_file) as f:
                data = json.load(f)
                self.methods['DRA Adaptive'] = data
                print(f"  ✓ Loaded DRA Adaptive")
        else:
            print(f"  ⚠️  Missing: {dra_file}")
        
        print(f"\nTotal methods loaded: {len(self.methods)}\n")
    
    def generate_comparison_table(self) -> pd.DataFrame:
        """生成对比表格"""
        print("Generating comparison table...\n")
        
        rows = []
        
        for method_name, data in self.methods.items():
            metrics = data['metrics']
            
            # 提取关键指标
            row = {
                'Method': method_name,
                'BLEU-4': metrics['bleu_4']['mean'],
                'ROUGE-1': metrics['rouge1_f']['mean'],
                'ROUGE-L': metrics['rougeL_f']['mean'],
                'Token F1': metrics['token_f1']['mean'],
                'Avg Time (s)': metrics['efficiency']['avg_time_seconds'],
                'Throughput': metrics['efficiency']['samples_per_second'],
            }
            
            # DRA特有指标
            if 'dra_behavior' in metrics:
                dra = metrics['dra_behavior']
                row['Avg Rank'] = dra['rank_statistics']['mean']
                row['Param Savings %'] = dra['efficiency_estimate']['parameter_savings_percent']
            else:
                # 固定秩值
                rank = data.get('rank', 0)
                row['Avg Rank'] = rank
                row['Param Savings %'] = (1 - rank / 32.0) * 100
            
            if 'gpu_memory_mb' in metrics:
                row['GPU Mem (MB)'] = metrics['gpu_memory_mb']
            
            rows.append(row)
        
        df = pd.DataFrame(rows)
        
        # 按方法排序
        method_order = ['Fixed r=8', 'Fixed r=16', 'Fixed r=32', 'DRA Adaptive']
        df['Method'] = pd.Categorical(df['Method'], categories=method_order, ordered=True)
        df = df.sort_values('Method')
        
        return df
    
    def display_comparison_table(self, df: pd.DataFrame):
        """显示对比表格"""
        print(f"{'='*80}")
        print("PERFORMANCE COMPARISON")
        print(f"{'='*80}\n")
        
        # 格式化输出
        print(df.to_string(index=False, float_format=lambda x: f'{x:.4f}'))
        print()
        
        # 计算相对提升（相对于r=8）
        if 'Fixed r=8' in df['Method'].values:
            baseline_idx = df[df['Method'] == 'Fixed r=8'].index[0]
            
            print(f"\n{'='*80}")
            print("IMPROVEMENTS vs Fixed r=8 (Baseline)")
            print(f"{'='*80}\n")
            
            for idx, row in df.iterrows():
                if row['Method'] == 'Fixed r=8':
                    continue
                
                method = row['Method']
                bleu_imp = (row['BLEU-4'] / df.loc[baseline_idx, 'BLEU-4'] - 1) * 100
                rouge_imp = (row['ROUGE-L'] / df.loc[baseline_idx, 'ROUGE-L'] - 1) * 100
                speed_imp = (row['Throughput'] / df.loc[baseline_idx, 'Throughput'] - 1) * 100
                
                print(f"{method}:")
                print(f"  BLEU-4:     {bleu_imp:+.1f}%")
                print(f"  ROUGE-L:    {rouge_imp:+.1f}%")
                print(f"  Throughput: {speed_imp:+.1f}%")
                print()
    
    def analyze_quality_vs_efficiency(self, df: pd.DataFrame):
        """分析质量和效率的权衡"""
        print(f"{'='*80}")
        print("QUALITY vs EFFICIENCY TRADE-OFF")
        print(f"{'='*80}\n")
        
        # 计算综合质量分数
        df['Quality Score'] = (
            df['BLEU-4'] * 0.25 +
            df['ROUGE-1'] * 0.25 +
            df['ROUGE-L'] * 0.25 +
            df['Token F1'] * 0.25
        )
        
        # 计算效率分数（归一化）
        max_throughput = df['Throughput'].max()
        df['Efficiency Score'] = df['Throughput'] / max_throughput
        
        # 综合得分
        df['Overall Score'] = df['Quality Score'] * 0.6 + df['Efficiency Score'] * 0.4
        
        print("Rankings:\n")
        
        print("By Quality:")
        quality_rank = df.nlargest(len(df), 'Quality Score')[['Method', 'Quality Score']]
        for i, (_, row) in enumerate(quality_rank.iterrows(), 1):
            print(f"  {i}. {row['Method']:<20s} {row['Quality Score']:.4f}")
        
        print("\nBy Efficiency:")
        eff_rank = df.nlargest(len(df), 'Efficiency Score')[['Method', 'Efficiency Score']]
        for i, (_, row) in enumerate(eff_rank.iterrows(), 1):
            print(f"  {i}. {row['Method']:<20s} {row['Efficiency Score']:.4f}")
        
        print("\nBy Overall (60% Quality + 40% Efficiency):")
        overall_rank = df.nlargest(len(df), 'Overall Score')[['Method', 'Overall Score']]
        for i, (_, row) in enumerate(overall_rank.iterrows(), 1):
            print(f"  {i}. {row['Method']:<20s} {row['Overall Score']:.4f}")
        
        print()
    
    def generate_visualizations(self, df: pd.DataFrame, output_dir: Path):
        """生成可视化图表"""
        print("Generating visualizations...")
        
        viz_dir = output_dir / "visualizations"
        viz_dir.mkdir(parents=True, exist_ok=True)
        
        # 设置样式
        sns.set_style("whitegrid")
        plt.rcParams['figure.figsize'] = (12, 8)
        
        # 1. 质量指标对比
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        quality_metrics = ['BLEU-4', 'ROUGE-1', 'ROUGE-L', 'Token F1']
        for ax, metric in zip(axes.flat, quality_metrics):
            df.plot(x='Method', y=metric, kind='bar', ax=ax, legend=False)
            ax.set_title(f'{metric} Comparison', fontsize=12, fontweight='bold')
            ax.set_ylabel(metric)
            ax.set_xlabel('')
            ax.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig(viz_dir / 'quality_metrics_comparison.png', dpi=300, bbox_inches='tight')
        print(f"  ✓ Saved: quality_metrics_comparison.png")
        plt.close()
        
        # 2. 效率指标对比
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        df.plot(x='Method', y='Avg Time (s)', kind='bar', ax=axes[0], legend=False, color='coral')
        axes[0].set_title('Average Inference Time', fontsize=12, fontweight='bold')
        axes[0].set_ylabel('Time (seconds)')
        axes[0].tick_params(axis='x', rotation=45)
        
        df.plot(x='Method', y='Throughput', kind='bar', ax=axes[1], legend=False, color='skyblue')
        axes[1].set_title('Throughput', fontsize=12, fontweight='bold')
        axes[1].set_ylabel('Samples/second')
        axes[1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig(viz_dir / 'efficiency_metrics_comparison.png', dpi=300, bbox_inches='tight')
        print(f"  ✓ Saved: efficiency_metrics_comparison.png")
        plt.close()
        
        # 3. 质量-效率散点图
        fig, ax = plt.subplots(figsize=(10, 8))
        
        for _, row in df.iterrows():
            ax.scatter(row['Avg Time (s)'], row['ROUGE-L'], s=200, alpha=0.6)
            ax.annotate(row['Method'], 
                       (row['Avg Time (s)'], row['ROUGE-L']),
                       textcoords="offset points",
                       xytext=(0,10),
                       ha='center',
                       fontsize=10)
        
        ax.set_xlabel('Average Time (seconds)', fontsize=12)
        ax.set_ylabel('ROUGE-L F1', fontsize=12)
        ax.set_title('Quality vs Efficiency Trade-off', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(viz_dir / 'quality_efficiency_tradeoff.png', dpi=300, bbox_inches='tight')
        print(f"  ✓ Saved: quality_efficiency_tradeoff.png")
        plt.close()
        
        # 4. DRA秩值分布（如果有DRA数据）
        if 'DRA Adaptive' in self.methods:
            dra_data = self.methods['DRA Adaptive']
            if 'dra_behavior' in dra_data['metrics']:
                rank_dist = dra_data['metrics']['dra_behavior']['rank_distribution']
                
                fig, ax = plt.subplots(figsize=(10, 6))
                ranks = sorted(rank_dist.keys())
                counts = [rank_dist[str(r)] for r in ranks]
                
                ax.bar([str(r) for r in ranks], counts, color='steelblue', alpha=0.7)
                ax.set_xlabel('LoRA Rank', fontsize=12)
                ax.set_ylabel('Frequency', fontsize=12)
                ax.set_title('DRA Rank Selection Distribution', fontsize=14, fontweight='bold')
                ax.grid(True, alpha=0.3, axis='y')
                
                plt.tight_layout()
                plt.savefig(viz_dir / 'dra_rank_distribution.png', dpi=300, bbox_inches='tight')
                print(f"  ✓ Saved: dra_rank_distribution.png")
                plt.close()
        
        print()
    
    def save_comparison_report(self, df: pd.DataFrame, output_dir: Path):
        """保存对比报告"""
        print("Saving comparison report...")
        
        # CSV格式
        csv_file = output_dir / "method_comparison.csv"
        df.to_csv(csv_file, index=False)
        print(f"  ✓ Saved: {csv_file}")
        
        # Markdown格式（适合论文）
        md_file = output_dir / "method_comparison.md"
        with open(md_file, 'w', encoding='utf-8') as f:
            f.write("# DRA Method Comparison\n\n")
            f.write("## Performance Metrics\n\n")
            f.write(df.to_markdown(index=False, floatfmt=".4f"))
            f.write("\n\n")
            
            # 添加关键发现
            f.write("## Key Findings\n\n")
            
            best_quality = df.loc[df['ROUGE-L'].idxmax(), 'Method']
            best_efficiency = df.loc[df['Throughput'].idxmax(), 'Method']
            
            f.write(f"- **Best Quality**: {best_quality} (ROUGE-L: {df['ROUGE-L'].max():.4f})\n")
            f.write(f"- **Best Efficiency**: {best_efficiency} (Throughput: {df['Throughput'].max():.2f} samples/s)\n")
            
            if 'DRA Adaptive' in df['Method'].values:
                dra_row = df[df['Method'] == 'DRA Adaptive'].iloc[0]
                f.write(f"- **DRA Average Rank**: {dra_row['Avg Rank']:.1f}\n")
                f.write(f"- **DRA Parameter Savings**: {dra_row['Param Savings %']:.1f}%\n")
        
        print(f"  ✓ Saved: {md_file}")
        print()
    
    def run_analysis(self):
        """运行完整分析"""
        # 加载结果
        self.load_all_results()
        
        if len(self.methods) == 0:
            print("❌ No results found! Please run evaluations first.")
            return
        
        # 生成对比表格
        df = self.generate_comparison_table()
        
        # 显示对比
        self.display_comparison_table(df)
        
        # 分析质量-效率权衡
        self.analyze_quality_vs_efficiency(df)
        
        # 生成可视化
        self.generate_visualizations(df, self.results_dir)
        
        # 保存报告
        self.save_comparison_report(df, self.results_dir)
        
        print(f"{'='*80}")
        print("✅ Analysis complete!")
        print(f"{'='*80}\n")


def main():
    comparator = MethodComparator(results_dir="results/phase2_dra_comparison")
    comparator.run_analysis()


if __name__ == "__main__":
    main()
