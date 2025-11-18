#!/usr/bin/env python3
"""
测试Llama-3.1-8B模型加载和简单推理
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from oil_rag.models.dynamic_lora import DynamicLoRAModel

def test_llama_loading():
    print("="*70)
    print("测试Llama-3.1-8B-Instruct加载（4-bit量化）")
    print("="*70)
    
    print("\n1. 检查GPU...")
    if torch.cuda.is_available():
        print(f"✓ GPU可用: {torch.cuda.get_device_name(0)}")
        print(f"  显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    else:
        print("❌ 没有GPU，将使用CPU（会很慢）")
    
    print("\n2. 加载Llama-3.1-8B模型（这会下载约16GB，首次较慢）...")
    try:
        model = DynamicLoRAModel(
            base_model_name="meta-llama/Llama-3.1-8B-Instruct",
            r_max=32,
            lora_alpha=32,
            device="cuda" if torch.cuda.is_available() else "cpu",
            use_quantization=True  # 4-bit量化
        )
        print("✓ 模型加载成功！")
        
        # 显示内存占用
        if hasattr(model, 'get_memory_footprint'):
            mem_info = model.get_memory_footprint()
            print(f"\n模型内存占用:")
            print(f"  基础模型: {mem_info.get('base_model_mb', 0):.1f} MB")
            print(f"  LoRA参数: {mem_info.get('lora_params_mb', 0):.1f} MB")
            print(f"  总计: {mem_info.get('total_mb', 0):.1f} MB")
        
    except Exception as e:
        print(f"❌ 加载失败: {e}")
        return False
    
    print("\n3. 测试简单生成...")
    test_prompt = "What is the capital of France?"
    
    try:
        inputs = model.tokenizer(
            test_prompt,
            return_tensors="pt",
            padding=True
        ).to(model.device)
        
        print(f"  问题: {test_prompt}")
        
        with torch.no_grad():
            outputs = model.generate(
                input_ids=inputs['input_ids'],
                attention_mask=inputs['attention_mask'],
                max_length=50,
                num_beams=1,
                do_sample=False
            )
        
        answer = model.tokenizer.decode(outputs[0], skip_special_tokens=True)
        # 去掉prompt部分
        if test_prompt in answer:
            answer = answer.replace(test_prompt, "").strip()
        
        print(f"  回答: {answer[:100]}...")
        print("\n✓ 生成成功！")
        
    except Exception as e:
        print(f"❌ 生成失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    print("\n4. 测试DRA动态rank调整...")
    try:
        for rank in [4, 16, 32]:
            model.set_rank(rank)
            print(f"✓ 设置rank={rank}成功")
        print("\n✓ DRA功能正常！")
    except Exception as e:
        print(f"❌ DRA测试失败: {e}")
        return False
    
    print("\n" + "="*70)
    print("所有测试通过！Llama-3.1-8B准备就绪")
    print("="*70)
    return True

if __name__ == "__main__":
    success = test_llama_loading()
    sys.exit(0 if success else 1)
