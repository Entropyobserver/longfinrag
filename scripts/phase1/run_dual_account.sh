#!/bin/bash

echo "============================================================"
echo "Dual Account Silver QA Generation Script"
echo "============================================================"
echo ""
echo "This script will help you generate 300 Silver QA pairs"
echo "using two Google API accounts (150 pairs each)"
echo ""
echo "Prerequisites:"
echo "  - Two Google API keys ready"
echo "  - Bronze dataset already generated (bronze_qa_v1.jsonl)"
echo ""
echo "============================================================"
echo ""

cd /mnt/d/J/Desktop/language_technology/course/projects_AI/oil_rag_dra

echo "Step 1: Account 1 - Generate 150 Silver QA pairs"
echo "------------------------------------------------------------"
echo ""
echo "Please update .env file with your FIRST API key:"
echo "  GOOGLE_API_KEY=your_first_key_here"
echo ""
read -p "Press Enter after updating .env with Account 1 API key..."

echo ""
echo "Running refinement with Account 1..."
python scripts/phase1/step2_refine_silver.py 150 account1

if [ $? -eq 0 ]; then
    echo ""
    echo "✓ Account 1 completed!"
    wc -l data/test/silver_qa_account1.jsonl
else
    echo ""
    echo "✗ Account 1 failed. Please check errors above."
    exit 1
fi

echo ""
echo "============================================================"
echo "Step 2: Account 2 - Generate 150 Silver QA pairs"
echo "------------------------------------------------------------"
echo ""
echo "Please update .env file with your SECOND API key:"
echo "  GOOGLE_API_KEY=your_second_key_here"
echo ""
read -p "Press Enter after updating .env with Account 2 API key..."

echo ""
echo "Running refinement with Account 2..."
python scripts/phase1/step2_refine_silver.py 150 account2

if [ $? -eq 0 ]; then
    echo ""
    echo "✓ Account 2 completed!"
    wc -l data/test/silver_qa_account2.jsonl
else
    echo ""
    echo "✗ Account 2 failed. Please check errors above."
    exit 1
fi

echo ""
echo "============================================================"
echo "Step 3: Merge Results"
echo "------------------------------------------------------------"
echo ""
echo "Merging both accounts' results..."

cat data/test/silver_qa_account1.jsonl data/test/silver_qa_account2.jsonl > data/test/silver_qa_final.jsonl

TOTAL=$(wc -l < data/test/silver_qa_final.jsonl)
echo ""
echo "✓ Merge completed!"
echo "  Account 1: $(wc -l < data/test/silver_qa_account1.jsonl) pairs"
echo "  Account 2: $(wc -l < data/test/silver_qa_account2.jsonl) pairs"
echo "  Total: $TOTAL pairs"

if [ $TOTAL -ge 250 ]; then
    echo ""
    echo "✓ Success! You have enough Silver pairs for Gold validation."
else
    echo ""
    echo "⚠ Warning: Only $TOTAL pairs generated. Target was 300."
    echo "  Some API calls may have failed. Check logs above."
fi

echo ""
echo "============================================================"
echo "Next Steps:"
echo "============================================================"
echo ""
echo "1. Validate Gold dataset (manual review):"
echo "   python scripts/phase1/step3_validate_gold.py"
echo ""
echo "2. Run RAGAs evaluation:"
echo "   python scripts/phase1/step4_evaluate_ragas.py"
echo ""
echo "============================================================"
echo "Script completed!"
echo "============================================================"
