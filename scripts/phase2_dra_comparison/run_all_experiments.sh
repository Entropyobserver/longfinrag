#!/bin/bash
#
# DRA对比实验 - 完整运行脚本
#
# 这个脚本会依次运行所有DRA对比实验
#

set -e  # 遇到错误就停止

echo "=================================="
echo "DRA Comparison Experiment Suite"
echo "=================================="
echo ""

# 项目根目录
PROJECT_ROOT="/mnt/d/J/Desktop/language_technology/course/projects_AI/oil_rag_dra"
cd "$PROJECT_ROOT"

# 激活conda环境
echo "Activating conda environment..."
eval "$(conda shell.bash hook)"
conda activate oil_rag

echo ""
echo "Starting experiments..."
echo ""

# ============================================
# Experiment 1: Fixed Rank r=8
# ============================================
echo "=========================================="
echo "Experiment 1/4: Fixed Rank r=8"
echo "=========================================="
echo ""

python scripts/phase2_dra_comparison/step1_evaluate_fixed_rank.py --rank 8

echo ""
echo "✅ Experiment 1 complete!"
echo ""
sleep 5

# ============================================
# Experiment 2: Fixed Rank r=16
# ============================================
echo "=========================================="
echo "Experiment 2/4: Fixed Rank r=16"
echo "=========================================="
echo ""

python scripts/phase2_dra_comparison/step1_evaluate_fixed_rank.py --rank 16

echo ""
echo "✅ Experiment 2 complete!"
echo ""
sleep 5

# ============================================
# Experiment 3: Fixed Rank r=32
# ============================================
echo "=========================================="
echo "Experiment 3/4: Fixed Rank r=32"
echo "=========================================="
echo ""

python scripts/phase2_dra_comparison/step1_evaluate_fixed_rank.py --rank 32

echo ""
echo "✅ Experiment 3 complete!"
echo ""
sleep 5

# ============================================
# Experiment 4: DRA Adaptive
# ============================================
echo "=========================================="
echo "Experiment 4/4: DRA Adaptive"
echo "=========================================="
echo ""

python scripts/phase2_dra_comparison/step2_evaluate_dra_adaptive.py

echo ""
echo "✅ Experiment 4 complete!"
echo ""
sleep 5

# ============================================
# Analysis: Compare all methods
# ============================================
echo "=========================================="
echo "Analysis: Comparing all methods"
echo "=========================================="
echo ""

python scripts/phase2_dra_comparison/step3_compare_all_methods.py

echo ""
echo "=================================="
echo "🎉 ALL EXPERIMENTS COMPLETE!"
echo "=================================="
echo ""
echo "Results saved to: results/phase2_dra_comparison/"
echo ""
echo "Files generated:"
echo "  - fixed_rank_8_metrics.json"
echo "  - fixed_rank_16_metrics.json"
echo "  - fixed_rank_32_metrics.json"
echo "  - dra_adaptive_metrics.json"
echo "  - method_comparison.csv"
echo "  - method_comparison.md"
echo "  - visualizations/*.png"
echo ""
