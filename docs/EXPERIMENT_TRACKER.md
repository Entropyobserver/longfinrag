# 🧪 实验状态跟踪

## 📊 已完成的实验

### ✅ Experiment 1: Baseline (flan-t5-small)
**时间**: 完成  
**目的**: 建立性能基线  
**配置**:
- Model: google/flan-t5-small (80M params, 308MB)
- LoRA: 未使用DRA，默认配置
- Dataset: 200 Gold QA pairs

**结果**:
```json
{
  "rouge_l_f1": 0.1591,
  "rouge_1_f1": 0.1683,
  "rouge_2_f1": 0.0896,
  "bleu_4": 0.0329,
  "bleu_2": 0.0412,
  "bleu_1": 0.0550,
  "token_f1": 0.1684,
  "exact_match": 0.005
}
```

**位置**: `results/phase1_local/local_metrics.json` (旧数据)

**问题**:
- 66%答案质量差 (ROUGE-1 < 0.2)
- 许多答案只是 "[3]" 或不完整片段
- 模型太小，无法理解复杂领域术语

**论文用途**: Baseline对比

---

### ✅ Experiment 2: Llama-3.1-8B (无DRA对比)
**时间**: 2024-11-18完成  
**目的**: 测试更大模型的效果  
**配置**:
- Model: meta-llama/Llama-3.1-8B-Instruct (8B params, 4-bit → 5.4GB)
- LoRA: DRA enabled (但未分析秩值选择效果)
- Dataset: 200 Gold QA pairs

**结果**:
```json
{
  "rouge_l_f1": 0.3023,
  "rouge_1_f1": 0.3439,
  "rouge_2_f1": 0.2206,
  "bleu_4": 0.1350,
  "bleu_2": 0.1846,
  "bleu_1": 0.2492,
  "token_f1": 0.3698,
  "exact_match": 0.000
}
```

**提升**:
- ROUGE-L: +89.9%
- ROUGE-1: +104.8%
- BLEU-4: +309.1%
- Token F1: +120.2%

**位置**: `results/phase1_local/local_metrics.json`

**年份分析**:
- 2018年最好: ROUGE-L 0.4906 (接近商业标准0.45)
- 2023-2024最差: ROUGE-L 0.17-0.23 (训练截止日期问题)

**问题**:
- 11个样本"过度回答" (Gold<10词, Llama>50词)
- 2个样本"回答不足" (Gold>40词, Llama<20词)
- 仍未达到商业标准 (目标ROUGE-L > 0.45)

**论文用途**: 展示模型升级效果

---

### ✅ Experiment 3: Gold数据集质量分析
**时间**: 2024-11-18完成  
**目的**: 验证评估数据集是否可靠  

**结果**:
- 总样本: 200
- 质量评级: ⚠️ FAIR (20%问题率)
- 主要问题:
  - 极短答案: 10个 (5%) - 数值型问题，合理
  - 重复问题: 3个 (1.5%)
  - 缺少句号: 19个 (9.5%)
  - 高Q-A重叠: 4个 (2%)

**结论**: 
✅ Gold数据集质量基本可以，主要问题在Llama生成策略

**位置**: `results/phase1_quality_check/gold_quality_report.json`

**论文用途**: 数据集描述章节

---

## ⏳ 需要补充的核心实验

### 🔥 Experiment 4: DRA效果验证 (最重要！)
**状态**: ⚠️ 代码已实现，但未正式评估  
**目的**: 证明DRA的核心价值 - 自适应秩值选择  

**需要对比**:
1. **Fixed rank=8** (小秩值)
   - 预期: 速度快，质量略差
   
2. **Fixed rank=32** (大秩值)
   - 预期: 质量好，速度慢
   
3. **DRA adaptive** (r_min=4, r_max=32)
   - 预期: 质量接近r=32，速度接近r=8

**评估指标**:
- 质量: ROUGE-L, BLEU-4, Token F1
- 效率: 推理时间, GPU内存, 吞吐量
- DRA行为: 秩值分布, 简单/复杂查询的秩值选择

**脚本需求**:
```bash
# 需要创建这些脚本
scripts/phase2/
  ├── step1_evaluate_fixed_rank_8.py
  ├── step2_evaluate_fixed_rank_32.py
  ├── step3_evaluate_dra_adaptive.py
  └── step4_compare_all_methods.py
```

**预期论文表格**:
| Method | ROUGE-L | BLEU-4 | Avg Time | Speedup | GPU Mem |
|--------|---------|--------|----------|---------|---------|
| Fixed r=8 | 0.28? | 0.12? | 0.8s | 2.5x | 4.2GB |
| Fixed r=32 | 0.31? | 0.14? | 2.0s | 1.0x | 5.4GB |
| **DRA** | **0.30?** | **0.13?** | **1.2s** | **1.7x** | **4.8GB** |

---

### 🔄 Experiment 5: Prompt优化
**状态**: ⏳ 待执行  
**目的**: 解决"过度回答"和"回答不足"问题  

**对比方案**:
1. **通用Prompt** (当前)
   ```
   Answer the question based on context.
   ```

2. **类别感知Prompt** (优化)
   ```
   # For summary (数值型)
   "Provide only the specific number or value."
   
   # For fact_based (解释型)
   "Provide a concise explanation in 2-3 sentences."
   
   # For localization (引用型)
   "Quote the exact text from the document."
   ```

**评估**:
- 整体提升
- 按类别提升 (summary/fact_based/localization)
- 长度匹配改善

**预期效果**:
- 减少"过度回答"从11个→5个
- ROUGE-L: 0.30 → 0.35?

---

### 📊 Experiment 6: 消融实验 (Ablation Study)
**状态**: ⏳ 待执行  
**目的**: 分析各组件贡献  

**对比配置**:
1. **No RAG**: 只用Llama，无检索
2. **RAG + No Rerank**: 移除重排序
3. **RAG + No DRA**: 固定秩值
4. **Full System**: RAG + Rerank + DRA

**预期**:
```
No RAG:          ROUGE-L 0.10 (无上下文)
RAG + No Rerank: ROUGE-L 0.25 (检索不准确)
RAG + No DRA:    ROUGE-L 0.30 (固定r=32)
Full System:     ROUGE-L 0.30 (DRA节省计算)
```

**论文价值**: 证明每个组件的必要性

---

## 📋 实验执行计划

### Week 1: 核心DRA实验 (最高优先级)
- [ ] Day 1-2: 创建固定秩值评估脚本
- [ ] Day 3: 运行Fixed r=8 评估
- [ ] Day 4: 运行Fixed r=32 评估  
- [ ] Day 5: 运行DRA adaptive评估
- [ ] Day 6-7: 分析对比，撰写DRA章节

**输出**: 
- DRA性能对比表
- 秩值选择分布图
- 效率提升证明

### Week 2: Prompt优化和消融实验
- [ ] Day 1-2: 实现类别感知Prompt
- [ ] Day 3: 运行Prompt优化评估
- [ ] Day 4-5: 消融实验
- [ ] Day 6-7: 综合分析

**输出**:
- Prompt优化效果表
- 消融实验结果表

### Week 3: 论文撰写
- [ ] Introduction & Related Work
- [ ] Methodology章节
- [ ] Experiments & Results
- [ ] Analysis & Discussion
- [ ] Conclusion

---

## 🎯 论文核心论点

### 当前可以支撑的论点:
✅ "更大的模型显著提升领域QA性能" (flan-t5 vs Llama, +89% ROUGE-L)
✅ "4-bit量化使8B模型在8GB GPU可用" (16GB→5.4GB)
✅ "高质量评估数据对RAG系统至关重要" (Gold数据集构建流程)

### 需要实验支撑的论点:
⚠️ "DRA实现效率和质量平衡" (需要Exp 4)
⚠️ "类别感知Prompt改善答案质量" (需要Exp 5)
⚠️ "检索和重排序对性能关键" (需要Exp 6)

---

## 📁 文件组织建议

### 当前问题:
- 结果文件散落在多处
- 缺少统一的对比报告
- DRA相关分析缺失

### 建议结构:
```
results/
├── experiments/
│   ├── exp1_baseline_t5/
│   │   ├── metrics.json
│   │   ├── predictions.jsonl
│   │   └── analysis.txt
│   ├── exp2_llama_nodra/
│   │   ├── metrics.json
│   │   ├── predictions.jsonl
│   │   └── year_analysis.json
│   ├── exp3_gold_quality/
│   │   └── quality_report.json
│   ├── exp4_dra_comparison/  (新增)
│   │   ├── fixed_r8_metrics.json
│   │   ├── fixed_r32_metrics.json
│   │   ├── dra_adaptive_metrics.json
│   │   ├── rank_distribution.json
│   │   └── efficiency_analysis.json
│   ├── exp5_prompt_optimization/  (新增)
│   │   └── category_aware_metrics.json
│   └── exp6_ablation/  (新增)
│       └── component_analysis.json
└── paper_tables/  (新增)
    ├── table1_model_comparison.csv
    ├── table2_dra_efficiency.csv
    ├── table3_year_analysis.csv
    └── figure1_rank_distribution.png
```

---

## 💡 下一步行动

### 立即执行:
1. 创建 `scripts/phase2/` 目录
2. 实现固定秩值评估脚本
3. 运行DRA对比实验

### 本周目标:
- 完成Experiment 4 (DRA效果验证)
- 生成对比表格和可视化
- 确定DRA是否真的有优势

### 如果DRA效果不明显:
**备选论文角度**:
- 重点转向"领域适应" (Domain Adaptation)
- 强调"资源受限环境下的模型选择" (Model Selection)
- 突出"高质量数据集构建" (Dataset Construction)

---

## 🤔 关键问题

### Q1: DRA在当前设置下真的有优势吗？
**需要验证**: 
- Llama-3.1-8B是否足够大，以至于秩值差异不明显？
- 4-bit量化是否已经是瓶颈？

**如果DRA优势不明显**:
- 调整实验：测试更小的模型 (Llama-3.2-1B)
- 或者改变论文重点

### Q2: 当前性能0.30 vs 目标0.45，gap如何解释？
**可能原因**:
1. 数据集特性 (极短答案占比高)
2. ROUGE-L不适合评估数值型答案
3. 需要领域微调

**论文中处理**:
- 诚实讨论局限性
- 提出未来改进方向
- 强调在资源受限下已是最佳选择

### Q3: 论文创新点够吗？
**当前创新度评估**:
- DRA应用到RAG: ⭐⭐⭐ (如果效果明显)
- 领域数据集构建: ⭐⭐ (工程贡献)
- 小GPU运行大模型: ⭐ (已有技术的应用)

**建议**:
- 全力证明DRA的价值
- 如果不行，转向工程实践类论文

---

要我现在开始创建DRA对比实验脚本吗？这是支撑你论文的关键！
