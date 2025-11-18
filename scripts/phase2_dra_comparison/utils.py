"""
DRA实验辅助函数
"""

from oil_rag.core.system_builder import SystemBuilder
from oil_rag.core.rag_pipeline import DRARAGPipeline
from oil_rag.models.dynamic_lora import DynamicLoRAModel
from oil_rag.models.dra_controller import DRAController, FeatureExtractor


def build_rag_pipeline(r_max: int = 32, r_min: int = 4, use_quantization: bool = True) -> DRARAGPipeline:
    """
    构建完整的RAG Pipeline
    
    Args:
        r_max: 最大LoRA秩值
        r_min: 最小LoRA秩值 (DRA使用)
        use_quantization: 是否使用4-bit量化
    
    Returns:
        DRARAGPipeline实例
    """
    print("Building RAG Pipeline...")
    
    # 1. 构建检索器
    print("  [1/4] Building retriever...")
    retriever = SystemBuilder.build_hybrid_retriever(
        use_bm25=True,
        use_reranker=True
    )
    
    # 2. 构建生成器
    print("  [2/4] Building generator...")
    generator = DynamicLoRAModel(
        base_model_name="meta-llama/Llama-3.1-8B-Instruct",
        r_max=r_max,
        use_quantization=use_quantization
    )
    
    # 3. 构建DRA Controller
    print("  [3/4] Building DRA controller...")
    dra_controller = DRAController(r_min=r_min, r_max=r_max)
    feature_extractor = FeatureExtractor()
    
    # 4. 组装Pipeline
    print("  [4/4] Assembling pipeline...")
    pipeline = DRARAGPipeline(
        retriever=retriever,
        generator=generator,
        dra_controller=dra_controller,
        feature_extractor=feature_extractor
    )
    
    print("  ✓ RAG Pipeline ready\n")
    return pipeline
