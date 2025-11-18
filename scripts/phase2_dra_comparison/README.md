# Phase 2: DRA对比实验

## 📋 实验目标

对比**固定LoRA秩值** vs **DRA动态秩值选择**的性能和效率，验证DRA的核心价值。

## 🔬 实验设计

### 对比方法

1. **Fixed r=8** - 小秩值（快速但质量可能较差）
2. **Fixed r=16** - 中等秩值
3. **Fixed r=32** - 大秩值（质量好但速度慢）
4. **DRA Adaptive** - 动态秩值选择（目标：质量接近r=32，速度接近r=8）

### 评估指标

**质量指标**:
- BLEU-1/2/3/4
- ROUGE-1/2/L (Precision, Recall, F1)
- Token F1
- Exact Match

**效率指标**:
- 平均推理时间 (seconds)
- 吞吐量 (samples/second)
- GPU内存占用 (MB)

**DRA特有指标**:
- 秩值分布
- 平均秩值
- 参数节省百分比
- 按类别的秩值选择

## 🚀 运行实验

### 方法1: 一键运行所有实验

```bash
cd /mnt/d/J/Desktop/language_technology/course/projects_AI/oil_rag_dra
conda activate oil_rag

# 运行所有4个实验 + 对比分析 (预计需要30-60分钟)
./scripts/phase2_dra_comparison/run_all_experiments.sh
```

### 方法2: 单独运行每个实验

```bash
# 1. Fixed r=8 (最快，预计5-10分钟)
python scripts/phase2_dra_comparison/step1_evaluate_fixed_rank.py --rank 8

# 2. Fixed r=16 (中等速度，预计8-12分钟)
python scripts/phase2_dra_comparison/step1_evaluate_fixed_rank.py --rank 16

# 3. Fixed r=32 (最慢，预计10-15分钟)
python scripts/phase2_dra_comparison/step1_evaluate_fixed_rank.py --rank 32

# 4. DRA Adaptive (预计8-12分钟)
python scripts/phase2_dra_comparison/step2_evaluate_dra_adaptive.py

# 5. 对比分析 (1分钟)
python scripts/phase2_dra_comparison/step3_compare_all_methods.py
```

## 📊 结果输出

所有结果保存在 `results/phase2_dra_comparison/`:

```
results/phase2_dra_comparison/
├── fixed_rank_8_metrics.json       # Fixed r=8总体指标
├── fixed_rank_8_details.jsonl      # Fixed r=8详细结果
├── fixed_rank_16_metrics.json      # Fixed r=16总体指标
├── fixed_rank_16_details.jsonl     # Fixed r=16详细结果
├── fixed_rank_32_metrics.json      # Fixed r=32总体指标
├── fixed_rank_32_details.jsonl     # Fixed r=32详细结果
├── dra_adaptive_metrics.json       # DRA自适应总体指标
├── dra_adaptive_details.jsonl      # DRA自适应详细结果
├── method_comparison.csv           # 对比表格 (CSV)
├── method_comparison.md            # 对比表格 (Markdown)
└── visualizations/                 # 可视化图表
    ├── quality_metrics_comparison.png
    ├── efficiency_metrics_comparison.png
    ├── quality_efficiency_tradeoff.png
    └── dra_rank_distribution.png
```

## 📈 预期结果

### 假设1: DRA优势明显

| Method | ROUGE-L | BLEU-4 | Avg Time | Speedup | Avg Rank |
|--------|---------|--------|----------|---------|----------|
| Fixed r=8 | 0.25 | 0.10 | 0.8s | 2.5x | 8 |
| Fixed r=16 | 0.28 | 0.12 | 1.2s | 1.7x | 16 |
| Fixed r=32 | 0.30 | 0.14 | 2.0s | 1.0x | 32 |
| **DRA** | **0.29** | **0.13** | **1.2s** | **1.7x** | **~16** |

**结论**: ✅ DRA实现质量-效率平衡，论文主题成立

### 假设2: DRA优势不明显

| Method | ROUGE-L | BLEU-4 | Avg Time | Speedup |
|--------|---------|--------|----------|---------|
| Fixed r=8 | 0.28 | 0.12 | 0.8s | 2.5x |
| Fixed r=16 | 0.29 | 0.13 | 1.2s | 1.7x |
| Fixed r=32 | 0.30 | 0.14 | 2.0s | 1.0x |
| **DRA** | **0.29** | **0.13** | **1.9s** | **1.1x** |

**结论**: ⚠️ DRA未显著改善，需调整论文角度：
- 重点转向"领域数据集构建"
- 强调"资源受限环境优化"
- 分析"为什么DRA在此场景效果有限"

## 🎯 关键问题

### Q1: 为什么要对比固定秩值？

**答**: 证明DRA的价值需要基线对比：
- 固定小秩值（r=8）：快但质量差
- 固定大秩值（r=32）：质量好但慢
- DRA：自适应选择，兼顾两者

### Q2: 如果所有方法性能都差不多怎么办？

**可能原因**:
1. **模型太大**: Llama-3.1-8B已经很强，秩值差异不明显
2. **量化瓶颈**: 4-bit量化已经是瓶颈，秩值优化空间有限
3. **任务简单**: 如果200个QA问题都不复杂，DRA没必要调整

**解决方案**:
- 测试更小的模型 (Llama-3.2-1B)
- 增加复杂查询的比例
- 调整DRA的r_min和r_max范围

### Q3: DRA Controller是随机初始化的吗？

**当前状态**: 是的，DRA Controller是随机初始化的神经网络

**改进方向**:
1. **训练DRA Controller**: 用Gold数据集微调DRA
2. **启发式规则**: 根据查询长度/复杂度设定规则
3. **强化学习**: 用质量-效率reward训练

## 🔧 调试建议

### 如果实验出错

1. **检查GPU内存**:
```bash
nvidia-smi
# 确保有足够VRAM (至少6GB可用)
```

2. **测试单个样本**:
```python
from oil_rag.core.system_builder import SystemBuilder

builder = SystemBuilder()
rag = builder.build_complete_system()

# 设置固定秩值
rag.generator.set_rank(8)

# 测试
result = rag.answer_question("What is the company's revenue in 2018?")
print(result['answer'])
```

3. **减少样本数量**:
```python
# 在评估脚本中，只评估前10个样本
gold_data = gold_data[:10]
```

## 📝 论文使用

### Table 1: Method Comparison (直接复制到论文)

运行完成后，查看 `method_comparison.md`，直接复制表格

### Figure 1: Quality-Efficiency Trade-off

使用 `visualizations/quality_efficiency_tradeoff.png`

### Figure 2: DRA Rank Distribution

使用 `visualizations/dra_rank_distribution.png`

展示DRA如何为不同查询选择不同秩值

## ⏱️ 预计时间

- Fixed r=8: 5-10分钟
- Fixed r=16: 8-12分钟
- Fixed r=32: 10-15分钟
- DRA Adaptive: 8-12分钟
- 对比分析: 1分钟

**总计**: 30-50分钟

## 💡 下一步

实验完成后：

1. **查看对比报告**: `results/phase2_dra_comparison/method_comparison.md`
2. **分析DRA行为**: 检查秩值分布是否合理
3. **确定论文角度**: 
   - DRA有效 → 重点写DRA
   - DRA效果一般 → 调整论文主题
4. **撰写论文章节**: 使用生成的表格和图表

---

**问题或建议**: 运行过程中遇到任何问题，请查看日志或联系我
