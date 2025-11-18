#!/usr/bin/env python3

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import json
import random
import re
from typing import List, Dict
import pickle


class QADatasetGenerator:
    
    def __init__(self):
        pass
    
    def load_documents(self, documents_pkl: str = "models/documents.pkl") -> List[Dict]:
        with open(documents_pkl, 'rb') as f:
            documents = pickle.load(f)
        print(f"Loaded {len(documents)} documents")
        return documents
    
    def extract_sentences(self, text: str) -> List[str]:
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if len(s.strip()) > 30]
        return sentences
    
    def extract_keywords(self, text: str) -> List[str]:
        words = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', text)
        numbers = re.findall(r'\d+(?:[.,]\d+)*(?:\s*(?:million|billion|thousand|%|kg|boe))?', text)
        return words + numbers
    
    def generate_keyword_question(self, doc: Dict) -> Dict:
        text = doc.get('text', '')
        keywords = self.extract_keywords(text)
        
        if not keywords:
            return None
        
        keyword = random.choice(keywords)
        year = doc.get('year', 2023)
        
        questions = [
            f"What information is provided about {keyword} in {year}?",
            f"What does the {year} report mention about {keyword}?",
            f"What are the details regarding {keyword} for {year}?",
        ]
        
        question = random.choice(questions)
        
        return {
            'id': f"kw_{doc['id']}_{random.randint(1000, 9999)}",
            'question': question,
            'doc_id': doc['id'],
            'year': year,
            'category': 'keyword_based',
            'answer': text[:500]
        }
    
    def generate_sentence_question(self, doc: Dict) -> Dict:
        text = doc.get('text', '')
        sentences = self.extract_sentences(text)
        
        if not sentences:
            return None
        
        sentence = random.choice(sentences)
        year = doc.get('year', 2023)
        
        first_words = ' '.join(sentence.split()[:5])
        
        questions = [
            f"What information starts with '{first_words}' in the {year} report?",
            f"What does the {year} report say about content starting with '{first_words}'?",
            f"Find the section in {year} that begins with '{first_words}'",
        ]
        
        question = random.choice(questions)
        
        return {
            'id': f"sent_{doc['id']}_{random.randint(1000, 9999)}",
            'question': question,
            'doc_id': doc['id'],
            'year': year,
            'category': 'sentence_based',
            'answer': sentence
        }
    
    def generate_section_question(self, doc: Dict) -> Dict:
        text = doc.get('text', '')
        section = doc.get('section', 'general')
        year = doc.get('year', 2023)
        
        questions = [
            f"What information is in the {section} section for {year}?",
            f"What does {year} report contain in {section}?",
            f"Retrieve content from {section} section in {year}",
        ]
        
        question = random.choice(questions)
        
        return {
            'id': f"sec_{doc['id']}_{random.randint(1000, 9999)}",
            'question': question,
            'doc_id': doc['id'],
            'year': year,
            'category': 'section_based',
            'answer': text[:500]
        }
    
    def generate_qa_dataset(self, 
                          documents_pkl: str = "models/documents.pkl",
                          output_file: str = "data/test/test_qa.jsonl",
                          num_samples: int = 200) -> str:
        
        print("Starting QA dataset generation...")
        
        documents = self.load_documents(documents_pkl)
        
        if len(documents) > num_samples:
            sampled_docs = random.sample(documents, num_samples)
        else:
            sampled_docs = documents
        
        all_questions = []
        
        for i, doc in enumerate(sampled_docs):
            if i % 50 == 0:
                print(f"Progress: {i}/{len(sampled_docs)}")
            
            try:
                methods = [
                    self.generate_keyword_question,
                    self.generate_sentence_question,
                    self.generate_section_question
                ]
                
                method = random.choice(methods)
                qa = method(doc)
                
                if qa:
                    all_questions.append(qa)
                    
            except Exception as e:
                print(f"Error processing document {doc.get('id')}: {e}")
                continue
        
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            for question in all_questions:
                f.write(json.dumps(question, ensure_ascii=False) + '\n')
        
        print(f"QA dataset generated successfully")
        print(f"Total questions: {len(all_questions)}")
        print(f"Output file: {output_path}")
        
        return str(output_path)


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate QA dataset from indexed documents')
    parser.add_argument('--documents_pkl', default='models/documents.pkl',
                       help='Path to documents pickle file')
    parser.add_argument('--output_file', default='data/test/test_qa.jsonl',
                       help='Output file path')
    parser.add_argument('--num_samples', type=int, default=200,
                       help='Number of documents to sample')
    
    args = parser.parse_args()
    
    generator = QADatasetGenerator()
    
    output_file = generator.generate_qa_dataset(
        documents_pkl=args.documents_pkl,
        output_file=args.output_file,
        num_samples=args.num_samples
    )
    
    print(f"Dataset generated: {output_file}")


if __name__ == "__main__":
    main()