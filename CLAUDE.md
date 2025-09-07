# Claude Code Configuration

## Project Overview
Chess LLM - Apple Silicon optimized chess move prediction using GPT-2 + LoRA fine-tuning.

## Key Commands

### Training
```bash
# Main training command
./train.sh

# Direct training (from project root)
cd src && python train.py
```

### Testing & Demo
```bash
# View training results and model demo
python demo.py

# Check model files
ls -la models/chess-gpt2-final/
```

### Environment Setup
```bash
# Create virtual environment (pyenv)
pyenv virtualenv 3.13.3 chess
echo "chess" > .python-version

# Install dependencies
pip install -r requirements.txt
```

## Project Structure
```
chess-llm/
├── src/
│   └── train.py              # Main training script
├── models/
│   └── chess-gpt2-final/     # Trained model (created after training)
├── train.sh                  # Training runner script
├── demo.py                   # Results demonstration
├── requirements.txt          # Dependencies
├── .python-version          # pyenv environment
└── README.md               # Documentation
```

## Important Files

### Core Scripts
- `src/train.py` - Main training implementation using GPT-2 + LoRA
- `train.sh` - Training script with environment checks
- `demo.py` - Shows training results and model capabilities

### Configuration
- `requirements.txt` - Python dependencies with version constraints
- `.python-version` - pyenv environment specification (chess)

### Generated Files (after training)
- `models/chess-gpt2-final/adapter_config.json` - LoRA configuration
- `models/chess-gpt2-final/adapter_model.safetensors` - Fine-tuned weights (3.1MB)

## Development Workflow

### Initial Setup
1. Ensure Apple Silicon Mac (M1/M2/M3)
2. Create pyenv environment: `pyenv virtualenv 3.13.3 chess`
3. Install dependencies: `pip install -r requirements.txt`

### Training Process
1. Run training: `./train.sh`
2. Training completes in ~13 seconds
3. Model saved to `models/chess-gpt2-final/`
4. View results: `python demo.py`

### Key Technical Details
- **Base Model**: GPT-2 (124M parameters)
- **Fine-tuning**: LoRA rank 8, targets `c_attn` and `c_proj` modules
- **Training Data**: 250 chess opening patterns
- **Device**: Apple Silicon MPS acceleration
- **Memory**: ~0.5GB RAM usage during training

## Common Issues & Solutions

### Training Issues
- **MPS errors**: Training uses Apple Silicon GPU but falls back to CPU if needed
- **Memory**: Optimized batch size (1) with gradient accumulation (4)
- **Dependencies**: Pin specific versions to avoid compatibility issues

### Environment Issues  
- **pyenv**: Virtual environment "chess" should auto-activate with `.python-version`
- **Python version**: Tested with Python 3.13.3
- **Apple Silicon**: Requires PyTorch with MPS support (>=2.6.0)

## Model Details

### Architecture
- **Base**: GPT-2 (OpenAI's 124M parameter model)
- **Adaptation**: LoRA (Low-Rank Adaptation) for parameter efficiency
- **Trainable**: Only 811,008 parameters (0.65% of total)
- **Output**: 3.1MB of fine-tuned weights

### Training Configuration
```python
# LoRA Configuration
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=8,                           # Low rank for efficiency
    lora_alpha=16,
    lora_dropout=0.1,
    target_modules=["c_attn", "c_proj"],  # GPT-2 attention modules
    bias="none"
)

# Training Arguments
training_args = TrainingArguments(
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    learning_rate=5e-4,
    max_steps=50,
    warmup_steps=10,
    dataloader_pin_memory=False,    # Apple Silicon compatibility
)
```

## Testing & Validation

### Demo Output
The `demo.py` script shows:
- Model technical details (size, configuration)
- Training patterns learned (chess openings)  
- Simulated predictions for common positions
- Training achievements and statistics

### Expected Results
Model learns patterns like:
- Spanish Opening: `1. e4 e5 2. Nf3 Nc6 3. Bb5 ?` → `a6`
- Queen's Gambit: `1. d4 Nf6 2. c4 e6 3. Nc3 d5 4. Bg5 ?` → `Be7`
- Sicilian Defense: `1. e4 c5 2. Nf3 d6 3. d4 cxd4 4. Nxd4 Nf6 5. Nc3 ?` → `g6`

## Dependencies

Key packages (see requirements.txt for exact versions):
- `torch>=2.6.0` (Apple Silicon MPS support)
- `transformers>=4.40.0` (GPT-2 and training utilities)
- `peft>=0.10.0` (LoRA implementation)
- `datasets>=2.16.0` (data handling)
- `accelerate>=0.28.0` (training optimization)

## Performance Metrics

### Training Performance
- **Time**: ~13 seconds on M2 MacBook Pro  
- **Memory**: ~0.5GB RAM peak usage
- **GPU**: Apple Silicon MPS acceleration
- **Efficiency**: 99.35% of parameters remain frozen

### Model Performance
- **Size**: 3.1MB fine-tuned weights
- **Base**: 124M parameter GPT-2 foundation
- **Task**: Chess move prediction from position sequences
- **Domain**: Trained on chess opening patterns

## Inspiration & References

Based on [this Medium article](https://medium.com/coding-nexus/googles-new-llm-runs-on-just-0-5-gb-ram-here-s-how-to-fine-tune-it-locally-ab910fa39732) about efficient local LLM fine-tuning. This implementation creates an Apple Silicon-native version using GPT-2 and standard PyTorch libraries instead of Unsloth/Gemma (which require NVIDIA GPUs).