#!/bin/bash
# 监控Llama生成进度

LOGFILE="results/llama_generation.log"
PRED_FILE="results/phase1_ragas/predictions.jsonl"

echo "=================================="
echo "监控Llama-3.1-8B生成进度"
echo "=================================="
echo ""

while true; do
    clear
    echo "时间: $(date '+%H:%M:%S')"
    echo "=================================="
    
    # 检查进程
    if ps aux | grep -q "[p]ython scripts/phase1/step4_evaluate_ragas.py"; then
        echo "✓ 进程运行中"
        
        # GPU显存
        echo ""
        echo "GPU显存使用:"
        nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader
        
        # 日志最后10行
        echo ""
        echo "最新日志:"
        tail -10 "$LOGFILE" | grep -E "✓|\[|Generated|Loading|Error" || tail -3 "$LOGFILE"
        
        # 检查predictions
        echo ""
        if [ -f "$PRED_FILE" ]; then
            COUNT=$(wc -l < "$PRED_FILE")
            echo "✓ 已生成: $COUNT/200 predictions"
            
            if [ "$COUNT" -ge 200 ]; then
                echo ""
                echo "=================================="
                echo "🎉 生成完成！"
                echo "=================================="
                echo ""
                echo "运行评估:"
                echo "  python scripts/phase1/step4_evaluate_local.py"
                break
            fi
        else
            echo "⏳ 正在初始化模型..."
        fi
        
    else
        echo "❌ 进程已停止"
        echo ""
        echo "查看日志:"
        echo "  tail -50 $LOGFILE"
        break
    fi
    
    sleep 10
done
