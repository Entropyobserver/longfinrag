import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import nest_asyncio
nest_asyncio.apply()

import json
import os
import time
import torch
from tqdm import tqdm
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

from config.config import config
from oil_rag.retrieval.embedder import DocumentEmbedder
from oil_rag.retrieval.indexer import FAISSIndexer
from oil_rag.retrieval.bm25_retriever import BM25Retriever
from oil_rag.retrieval.hybrid_retriever import HybridRetriever
from oil_rag.retrieval.reranker import BilingualReranker
from oil_rag.utils.logger import setup_logger

from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_recall,
    answer_correctness,
)
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import BaseRagasEmbeddings
from langchain_community.llms import HuggingFacePipeline
from transformers import pipeline


class Llama3Generator:
    """Local Llama 3 8B generator with 4-bit quantization"""
    
    def __init__(self, model_name="meta-llama/Meta-Llama-3-8B-Instruct", device="cuda"):
        self.logger = setup_logger("llama3_generator")
        self.logger.info(f"Loading Llama 3 model: {model_name}")
        
        # 4-bit quantization config for memory efficiency
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4"
        )
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True
        )
        self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Load model with quantization
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=quantization_config,
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=torch.float16
        )
        
        self.logger.info("Llama 3 model loaded successfully with 4-bit quantization")
    
    def generate(self, question: str, contexts: list, max_new_tokens: int = 512) -> str:
        """Generate answer using Llama 3"""
        
        # Format contexts
        context_text = "\n\n".join([
            f"[{i+1}] {ctx.get('text', '')[:500]}" 
            for i, ctx in enumerate(contexts)
        ])
        
        # Llama 3 instruction format
        messages = [
            {
                "role": "system",
                "content": "You are a helpful AI assistant specialized in analyzing oil and gas company financial reports. Answer questions accurately and concisely based on the provided context."
            },
            {
                "role": "user",
                "content": f"""Based on the following context, answer the question accurately and concisely.

Context:
{context_text}

Question: {question}

Answer:"""
            }
        ]
        
        # Apply chat template
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        # Tokenize
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=4096
        ).to(self.model.device)
        
        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=0.3,
                top_p=0.9,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        # Decode only the new tokens
        generated_text = self.tokenizer.decode(
            outputs[0][inputs['input_ids'].shape[1]:],
            skip_special_tokens=True
        )
        
        return generated_text.strip()


def get_llama3_llm_for_ragas(generator: Llama3Generator):
    """Reuse existing Llama 3 model for RAGAs evaluation"""
    logger = setup_logger("llama3_ragas")
    logger.info("Creating RAGAs LLM wrapper from existing model...")
    
    # Create text generation pipeline from existing model
    pipe = pipeline(
        "text-generation",
        model=generator.model,
        tokenizer=generator.tokenizer,
        max_new_tokens=512,
        temperature=0.1,
        top_p=0.9,
        do_sample=True
    )
    
    # Wrap in LangChain
    hf_llm = HuggingFacePipeline(pipeline=pipe)
    
    logger.info("RAGAs LLM wrapper created successfully (reusing existing model)")
    return LangchainLLMWrapper(hf_llm)


class RagasEmbeddingsAdapter(BaseRagasEmbeddings):
    """Adapter to use our DocumentEmbedder with RAGAs"""
    def __init__(self, embedder):
        self.embedder = embedder
    
    def embed_text(self, text: str):
        return self.embedder.embed_query(text)
    
    def embed_texts(self, texts: list):
        return self.embedder.embed_documents(texts)


def get_local_embeddings():
    """Initialize local embeddings for RAGAs evaluation"""
    logger = setup_logger("embeddings")
    logger.info(f"Loading local embeddings model: {config.models.embedding_model}")
    
    embedder = DocumentEmbedder(
        model_name=config.models.embedding_model,
        device=config.models.device
    )
    
    return RagasEmbeddingsAdapter(embedder)


def load_retriever():
    logger = setup_logger("load_retriever")
    
    logger.info("Loading embedder...")
    embedder = DocumentEmbedder(
        model_name=config.models.embedding_model,
        device=config.models.device
    )
    
    logger.info("Loading FAISS index...")
    indexer = FAISSIndexer(
        dimension=config.models.embedding_dim,
        nprobe=config.retrieval.nprobe
    )
    indexer.load()
    
    logger.info("Initializing BM25...")
    bm25_retriever = BM25Retriever(
        documents=indexer.documents,
        k1=config.retrieval.bm25_k1,
        b=config.retrieval.bm25_b
    )
    
    logger.info("Loading reranker...")
    reranker = BilingualReranker(
        model_name=config.models.reranker_model,
        device=config.models.device
    )
    
    logger.info("Building hybrid retriever...")
    retriever = HybridRetriever(
        embedder=embedder,
        indexer=indexer,
        bm25_retriever=bm25_retriever,
        reranker=reranker,
        fusion_method=config.retrieval.fusion_method,
        alpha=config.retrieval.fusion_alpha,
        dense_k=config.retrieval.dense_top_k,
        bm25_k=config.retrieval.bm25_top_k,
        final_k=config.retrieval.final_top_k
    )
    
    return retriever


def load_qa_dataset(filepath: str, num_samples: int = None):
    questions = []
    ground_truths = []
    
    with open(filepath, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if num_samples and i >= num_samples:
                break
            data = json.loads(line)
            questions.append(data.get("question"))
            answer = data.get("answer", data.get("ground_truth", ""))
            ground_truths.append(answer)
    
    return questions, ground_truths


def run_rag_pipeline(questions: list, retriever: HybridRetriever, generator: Llama3Generator):
    results = []
    
    for question in tqdm(questions, desc="Running RAG pipeline"):
        try:
            contexts_docs, _ = retriever.retrieve(
                question, 
                k=5, 
                use_bm25=True, 
                use_reranker=True
            )
            
            answer = generator.generate(question, contexts_docs)
            
            contexts = [doc.get("text", "") for doc in contexts_docs]
            
            results.append({
                "question": question,
                "contexts": contexts,
                "answer": answer,
            })
            
        except Exception as e:
            print(f"Error processing question: {question[:50]}... Error: {e}")
            results.append({
                "question": question,
                "contexts": [""],
                "answer": f"Error generating answer: {str(e)}",
            })
    
    return results


def main():
    logger = setup_logger("generation_eval")
    
    # Configuration
    qa_file = config.paths.data_dir / "test" / "test_qa.jsonl"
    num_samples = 50  # Start with 50, can reduce to 10 if needed
    skip_ragas_eval = os.getenv("SKIP_RAGAS", "false").lower() == "true"  # Set SKIP_RAGAS=true to skip evaluation
    
    logger.info(f"Loading {num_samples} questions from {qa_file}")
    questions, ground_truths = load_qa_dataset(str(qa_file), num_samples)
    
    logger.info("Initializing retriever...")
    retriever = load_retriever()
    
    logger.info("Initializing Llama 3 8B generator...")
    generator = Llama3Generator(
        model_name="meta-llama/Meta-Llama-3-8B-Instruct",
        device="cuda" if torch.cuda.is_available() else "cpu"
    )
    
    logger.info("Running end-to-end RAG pipeline with Llama 3...")
    rag_results = run_rag_pipeline(questions, retriever, generator)
    
    # Save intermediate results
    intermediate_path = config.paths.results_dir / "generation_results_llama3.json"
    with open(intermediate_path, 'w', encoding='utf-8') as f:
        json.dump(rag_results, f, ensure_ascii=False, indent=2)
    logger.info(f"Intermediate results saved to: {intermediate_path}")
    
    # Check if we should skip RAGAs evaluation
    if skip_ragas_eval:
        logger.info("Skipping RAGAs evaluation (SKIP_RAGAS=true)")
        logger.info("You can manually evaluate the results later or run with more GPU memory")
        return
    
    logger.info("Preparing data for RAGAs evaluation...")
    data_for_ragas = {
        "question": [res["question"] for res in rag_results],
        "answer": [res["answer"] for res in rag_results],
        "contexts": [res["contexts"] for res in rag_results],
        "ground_truth": ground_truths
    }
    
    dataset = Dataset.from_dict(data_for_ragas)
    
    logger.info("Initializing Llama 3 evaluator for RAGAs...")
    try:
        llama3_llm = get_llama3_llm_for_ragas(generator)
        logger.info("Llama 3 LLM initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize Llama 3 LLM: {e}")
        logger.info("Evaluation will be skipped, results already saved")
        return
    
    logger.info("Initializing local embeddings for RAGAs...")
    try:
        local_embeddings = get_local_embeddings()
        logger.info("Local embeddings initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize embeddings: {e}")
        return
    
    logger.info("Starting RAGAs evaluation with Llama 3 + Local Embeddings...")
    logger.info("This may take several minutes...")
    
    try:
        result = evaluate(
            dataset=dataset,
            metrics=[
                faithfulness,
                answer_relevancy,
                context_recall,
                answer_correctness,
            ],
            llm=llama3_llm,
            embeddings=local_embeddings,
            raise_exceptions=False
        )
        
        print("\n" + "="*80)
        print("RAGAs Evaluation Results with Llama 3 8B")
        print("="*80)
        print(result)
        
        df = result.to_pandas()
        output_path = config.paths.results_dir / "generation_evaluation_llama3.csv"
        df.to_csv(output_path, index=False)
        
        logger.info(f"Results saved to: {output_path}")
        
        print("\n" + "="*80)
        print("Summary Statistics")
        print("="*80)
        for metric in ["faithfulness", "answer_relevancy", "context_recall", "answer_correctness"]:
            if metric in df.columns:
                valid_scores = df[metric].dropna()
                if len(valid_scores) > 0:
                    mean_score = valid_scores.mean()
                    std_score = valid_scores.std()
                    print(f"{metric:20s}: Mean={mean_score:.3f}, Std={std_score:.3f}, Valid={len(valid_scores)}/{len(df)}")
        
        # Calculate overall score
        metrics = ["faithfulness", "answer_relevancy", "context_recall", "answer_correctness"]
        valid_means = []
        for metric in metrics:
            if metric in df.columns:
                valid = df[metric].dropna()
                if len(valid) > 0:
                    valid_means.append(valid.mean())
        
        if valid_means:
            overall = sum(valid_means) / len(valid_means)
            print(f"\n{'Overall Score':20s}: {overall:.3f}")
            print("\nThis is your BASELINE score. After fine-tuning, you should see significant improvement!")
        
    except Exception as e:
        logger.error(f"RAGAs evaluation failed: {e}")
        
        import traceback
        logger.error(f"Traceback:\n{traceback.format_exc()}")


if __name__ == "__main__":
    main()