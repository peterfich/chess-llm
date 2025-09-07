#!/bin/bash

# Chess LLM Training Script for Apple Silicon
echo "🏁 Starting Chess LLM Training (Apple Silicon Optimized)"

# Check if we're in the right directory
if [ ! -f "src/train.py" ]; then
    echo "❌ Error: train.py not found in src/"
    echo "Please run this script from the chess-llm project root directory"
    exit 1
fi

# Check if virtual environment is activated
if [ -z "$VIRTUAL_ENV" ]; then
    echo "⚠️  Note: Using pyenv environment (chess)"
    echo "If you encounter issues, ensure pyenv environment is active"
fi

echo "📦 Python Environment:"
python --version
echo "📦 PyTorch: $(python -c 'import torch; print(torch.__version__)')"

# Create models directory if it doesn't exist
mkdir -p models
echo "📁 Models directory ready"

echo ""
echo "🚀 Starting training..."
echo "This training is optimized for Apple Silicon (M1/M2/M3)"

cd src
python train.py

# Check if training was successful
if [ $? -eq 0 ]; then
    echo ""
    echo "✅ Training completed successfully!"
    echo "📁 Model saved to: models/chess-gpt2-final"
    echo ""
    echo "🎯 Next steps:"
    echo "  - View results: python demo.py"
    echo "  - Check model files: ls -la models/chess-gpt2-final/"
else
    echo ""
    echo "❌ Training failed!"
    exit 1
fi