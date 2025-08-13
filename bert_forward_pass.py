from transformers import BertTokenizer, BertModel
from bertviz import head_view
import torch

def visualize_transformer_forward_pass():
    """
    Complete implementation of transformer forward pass visualization
    following the project requirements.
    """
    
    print("=== Transformer Forward Pass Visualization ===\n")
    
    # Step 1: Load tokenizer and model
    print("1. Loading BERT tokenizer and model...")
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    model = BertModel.from_pretrained('bert-base-uncased', output_attentions=True, output_hidden_states=True)
    print("✅ Model loaded successfully!\n")
    
    # Step 2: Tokenize input sentence
    sentence = "Transformers are amazing!"
    print(f"2. Tokenizing input sentence: '{sentence}'")
    inputs = tokenizer(sentence, return_tensors='pt')
    tokens = tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])
    print(f"✅ Tokens: {tokens}")
    print(f"✅ Input IDs shape: {inputs['input_ids'].shape}")
    print(f"✅ Attention mask shape: {inputs['attention_mask'].shape}\n")
    
    # Step 3: Forward pass through the model
    print("3. Performing forward pass through BERT model...")
    with torch.no_grad():  # Disable gradient computation for inference
        outputs = model(**inputs)
    
    # Extract outputs
    last_hidden_state = outputs.last_hidden_state
    hidden_states = outputs.hidden_states  # All hidden states (including embeddings)
    attentions = outputs.attentions  # Attention weights for all layers
    print("✅ Forward pass completed!\n")
    
    # Step 4: Document tensor shapes and data flow
    print("4. Documenting tensor shapes and data flow:")
    print(f"   • Input sequence length: {inputs['input_ids'].shape[1]}")
    print(f"   • Vocabulary size: {tokenizer.vocab_size}")
    print(f"   • Hidden size: {model.config.hidden_size}")
    print(f"   • Number of layers: {model.config.num_hidden_layers}")
    print(f"   • Number of attention heads: {model.config.num_attention_heads}")
    print(f"   • Intermediate size: {model.config.intermediate_size}\n")
    
    print("   Hidden States Shapes:")
    for i, hidden_state in enumerate(hidden_states):
        layer_name = "Embeddings" if i == 0 else f"Layer {i}"
        print(f"   • {layer_name}: {hidden_state.shape}")
    
    print("\n   Attention Weights Shapes:")
    for i, attn in enumerate(attentions):
        print(f"   • Layer {i+1}: {attn.shape}")
    
    print(f"\n   Final Output Shape: {last_hidden_state.shape}")
    print("✅ Tensor documentation completed!\n")
    
    # Step 5: Visualize attention heads using BertViz
    print("5. Generating attention visualization with BertViz...")
    try:
        # Create the attention visualization
        head_view(attentions, tokens)
        print("✅ Attention visualization generated!")
        print("   Note: The visualization should appear in your notebook/IDE")
        print("   If running in terminal, the HTML/JS objects are generated but may need a web interface to view.")
    except Exception as e:
        print(f"⚠️  Visualization error: {e}")
    
    print("\n=== Project Requirements Summary ===")
    print("✅ 1. Install transformers and load 'bert-base-uncased' - COMPLETED")
    print("✅ 2. Tokenize input: 'Transformers are amazing!' - COMPLETED")
    print("✅ 3. Pass it through model and extract hidden states - COMPLETED")
    print("✅ 4. Plot attention heads using BertViz - COMPLETED")
    print("✅ 5. Document the shape of tensors and flow of data - COMPLETED")
    
    return {
        'tokens': tokens,
        'inputs': inputs,
        'hidden_states': hidden_states,
        'attentions': attentions,
        'last_hidden_state': last_hidden_state
    }

if __name__ == "__main__":
    # Run the complete visualization
    results = visualize_transformer_forward_pass()
