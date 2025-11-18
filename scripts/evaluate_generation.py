import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import nest_asyncio
nest_asyncio.apply()

import json
import os
import time
from tqdm import tqdm
from datasets import Dataset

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
from langchain_community.chat_models import ChatLiteLLM

import google.generativeai as genai


class GeminiGenerator:
    def __init__(self, model_name="gemini-2.5-flash", temperature=0.3):
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("GOOGLE_API_KEY not found in environment variables")
        
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(model_name)
        self.temperature = temperature
    
    def generate(self, question: str, contexts: list) -> str:
        context_text = "\n\n".join([
            f"[{i+1}] {ctx.get('text', '')[:500]}" 
            for i, ctx in enumerate(contexts)
        ])
        
        prompt = f"""Based on the following context, answer the question accurately and concisely.

Context:
{context_text}

Question: {question}

Answer:"""
        
        try:
            response = self.model.generate_content(
                prompt,
                generation_config=genai.types.GenerationConfig(
                    temperature=self.temperature,
                    max_output_tokens=500,
                )
            )
            return response.text.strip()
        except Exception as e:
            return f"Error generating answer: {str(e)}"


def get_gemini_llm():
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("GOOGLE_API_KEY not found in environment variables")
    
    os.environ["GEMINI_API_KEY"] = api_key
    
    gemini_chat = ChatLiteLLM(
        model="gemini/gemini-2.5-flash",
        temperature=0,
        api_key=api_key,
        max_retries=3,
        timeout=120
    )
    
    return LangchainLLMWrapper(gemini_chat)


class RagasEmbeddingsAdapter(BaseRagasEmbeddings):
    """Adapter to use our DocumentEmbedder with RAGAs"""
    def __init__(self, embedder):
        self.embedder = embedder
    
    def embed_text(self, text: str):
        return self.embedder.embed_query(text)
    
    def embed_texts(self, texts: list):
        return self.embedder.embed_documents(texts)


def get_local_embeddings():
    """Initialize local embeddings for RAGAs evaluation using existing DocumentEmbedder"""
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


def run_rag_pipeline(questions: list, retriever: HybridRetriever, generator: GeminiGenerator):
    results = []
    total = len(questions)
    
    for i, question in enumerate(tqdm(questions, desc="Running RAG pipeline"), 1):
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
            
            if i < total:
                time.sleep(4)
            
        except Exception as e:
            print(f"Error processing question: {question[:50]}... Error: {e}")
            results.append({
                "question": question,
                "contexts": [""],
                "answer": f"Error generating answer: {str(e)}",
            })
            if i < total:
                time.sleep(4)
    
    return results


def diagnose_gemini_setup():
    logger = setup_logger("gemini_diagnose")
    
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        logger.error("GOOGLE_API_KEY not found in environment")
        return False
    
    logger.info(f"API Key found: {api_key[:20]}...")
    genai.configure(api_key=api_key)
    
    logger.info(f"Google Generative AI SDK Version: {genai.__version__}")
    
    logger.info("Listing available models...")
    try:
        models = genai.list_models()
        available = []
        for model in models:
            if 'generateContent' in model.supported_generation_methods:
                available.append(model.name)
        logger.info(f"Available models: {', '.join(available[:5])}...")
    except Exception as e:
        logger.error(f"Failed to list models: {e}")
        return False
    
    logger.info("Testing gemini-2.5-flash...")
    try:
        model = genai.GenerativeModel("gemini-2.5-flash")
        response = model.generate_content("Say hello in one word")
        logger.info(f"Test generation successful: {response.text}")
        return True
    except Exception as e:
        logger.error(f"Test generation failed: {e}")
        return False


def main():
    logger = setup_logger("generation_eval")
    
    logger.info("Running Gemini diagnostics...")
    if not diagnose_gemini_setup():
        logger.error("Gemini setup failed. Exiting.")
        return
    
    qa_file = config.paths.data_dir / "test" / "test_qa.jsonl"
    num_samples = 50
    
    logger.info(f"Loading {num_samples} questions from {qa_file}")
    questions, ground_truths = load_qa_dataset(str(qa_file), num_samples)
    
    logger.info("Initializing retriever...")
    retriever = load_retriever()
    
    logger.info("Initializing Gemini generator...")
    generator = GeminiGenerator(model_name="gemini-2.5-flash")
    
    logger.info("Running end-to-end RAG pipeline...")
    logger.info("Note: Processing with 4 second delay between requests to avoid rate limits")
    rag_results = run_rag_pipeline(questions, retriever, generator)
    
    logger.info("Preparing data for RAGAs evaluation...")
    data_for_ragas = {
        "question": [res["question"] for res in rag_results],
        "answer": [res["answer"] for res in rag_results],
        "contexts": [res["contexts"] for res in rag_results],
        "ground_truth": ground_truths
    }
    
    dataset = Dataset.from_dict(data_for_ragas)
    
    logger.info("Initializing Gemini evaluator for RAGAs...")
    try:
        gemini_llm = get_gemini_llm()
        logger.info("Gemini LLM initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize Gemini LLM: {e}")
        logger.info("Falling back to saving results without RAGAs evaluation")
        
        output_path = config.paths.results_dir / "generation_results_no_eval.json"
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(rag_results, f, ensure_ascii=False, indent=2)
        logger.info(f"Results saved to: {output_path}")
        return
    
    logger.info("Initializing local embeddings for RAGAs...")
    try:
        local_embeddings = get_local_embeddings()
        logger.info("Local embeddings initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize embeddings: {e}")
        logger.info("Falling back to saving results without RAGAs evaluation")
        
        output_path = config.paths.results_dir / "generation_results_no_eval.json"
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(rag_results, f, ensure_ascii=False, indent=2)
        logger.info(f"Results saved to: {output_path}")
        return
    
    logger.info("Starting RAGAs evaluation with Gemini + Local Embeddings...")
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
            llm=gemini_llm,
            embeddings=local_embeddings,
            raise_exceptions=False
        )
        
        print("\n" + "="*80)
        print("RAGAs Evaluation Results with Gemini")
        print("="*80)
        print(result)
        
        df = result.to_pandas()
        output_path = config.paths.results_dir / "generation_evaluation_gemini.csv"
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
        
    except Exception as e:
        logger.error(f"RAGAs evaluation failed: {e}")
        logger.info("Saving results without evaluation scores")
        
        import traceback
        logger.error(f"Traceback:\n{traceback.format_exc()}")
        
        output_path = config.paths.results_dir / "generation_results_no_scores.json"
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(rag_results, f, ensure_ascii=False, indent=2)
        logger.info(f"Results saved to: {output_path}")


if __name__ == "__main__":
    main()