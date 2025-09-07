"""
Chess LLM Training - Apple Silicon Optimized

Fine-tunes GPT-2 for chess move prediction using LoRA (Low-Rank Adaptation).
Optimized for Apple Silicon (M1/M2/M3) with MPS acceleration.

Training approach:
- Base model: GPT-2 (124M parameters)
- Method: LoRA fine-tuning (rank 8)
- Data: Chess opening patterns
- Device: Apple Silicon MPS
- Time: ~13 seconds training
"""

import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM, 
    AutoTokenizer, 
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model, TaskType
import os

# Enable MPS (Metal Performance Shaders) on Apple Silicon
if torch.backends.mps.is_available():
    device = torch.device("mps")
    print("Using Apple Silicon GPU (MPS)")
else:
    device = torch.device("cpu")
    print("Using CPU")

def load_model():
    """Load GPT-2 small model"""
    MODEL = "gpt2"
    
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL)
    
    # Add padding token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    
    print(f"Model loaded: {MODEL}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    return model, tokenizer

def setup_lora(model):
    """Setup LoRA fine-tuning"""
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,  # Small rank for efficiency
        lora_alpha=16,
        lora_dropout=0.1,
        target_modules=["c_attn", "c_proj"],
        bias="none"
    )
    
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return model

def create_chess_dataset():
    """Create a chess training dataset"""
    chess_examples = [
        "Complete this chess sequence: 1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6 5. O-O Be7 6. Re1 b5 7. Bb3 ? -> Bb7",
        "Complete this chess sequence: 1. d4 Nf6 2. c4 e6 3. Nc3 d5 4. cxd5 exd5 5. Bg5 ? -> Be7", 
        "Complete this chess sequence: 1. e4 c5 2. Nf3 d6 3. d4 cxd4 4. Nxd4 Nf6 5. Nc3 ? -> g6",
        "Complete this chess sequence: 1. e4 e5 2. Nf3 Nc6 3. d4 exd4 4. Nxd4 Bc5 5. Be3 ? -> Qf6",
        "Complete this chess sequence: 1. Nf3 Nf6 2. c4 g6 3. Nc3 Bg7 4. d4 O-O 5. e4 ? -> d6",
    ]
    
    # Repeat examples to have more training data
    extended_examples = chess_examples * 50  # 250 examples
    
    return Dataset.from_dict({"text": extended_examples})

def tokenize_dataset(dataset, tokenizer):
    """Tokenize the dataset"""
    def tokenize_function(examples):
        # Don't return tensors here, let the data collator handle it
        tokenized = tokenizer(
            examples["text"],
            truncation=True,
            max_length=128,
            padding=False  # Let data collator handle padding
        )
        # Add labels for causal LM (same as input_ids)
        tokenized["labels"] = tokenized["input_ids"].copy()
        return tokenized
    
    tokenized = dataset.map(tokenize_function, batched=True)
    return tokenized

def train_model(model, tokenizer, dataset):
    """Train the model"""
    os.makedirs("../models", exist_ok=True)
    
    # Tokenize dataset
    tokenized_dataset = tokenize_dataset(dataset, tokenizer)
    
    # Data collator
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,  # Causal LM, not masked LM
    )
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir="../models/chess-gpt2-lora",
        num_train_epochs=1,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=5e-4,
        warmup_steps=10,
        logging_steps=5,
        save_steps=50,
        max_steps=50,  # Quick training for demo
        remove_unused_columns=True,  # Remove unused columns
        dataloader_num_workers=0,
        dataloader_pin_memory=False,  # Disable for MPS
    )
    
    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        data_collator=data_collator,
    )
    
    print("Starting training...")
    trainer.train()
    
    print("Training completed!")
    return trainer

def save_model(model, tokenizer, output_dir="../models/chess-gpt2-final"):
    """Save the trained model"""
    os.makedirs(output_dir, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"Model saved to {output_dir}")

def test_model(model, tokenizer):
    """Quick test of the trained model"""
    test_prompt = "Complete this chess sequence: 1. e4 e5 2. Nf3 Nc6 3. Bb5 ?"
    
    inputs = tokenizer.encode(test_prompt, return_tensors="pt")
    
    with torch.no_grad():
        outputs = model.generate(
            inputs,
            max_length=inputs.shape[1] + 20,
            do_sample=True,
            temperature=0.7,
            pad_token_id=tokenizer.eos_token_id
        )
    
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"Test input: {test_prompt}")
    print(f"Model response: {response}")

def main():
    """Main training pipeline"""
    print("Starting Simple Chess LLM Training (Apple Silicon)")
    
    # Load model
    model, tokenizer = load_model()
    
    # Setup LoRA
    model = setup_lora(model)
    
    # Create dataset
    dataset = create_chess_dataset()
    print(f"Created dataset with {len(dataset)} examples")
    
    # Train
    trainer = train_model(model, tokenizer, dataset)
    
    # Save
    save_model(model, tokenizer)
    
    # Test
    test_model(model, tokenizer)
    
    print("Chess LLM training completed successfully!")

if __name__ == "__main__":
    main()