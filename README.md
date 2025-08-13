# BERT Visualization Project

## Project Overview
This project demonstrates the visualization of a transformer forward pass using the BERT model. It tokenizes a sample sentence, passes it through the model, and visualizes the attention weights using BertViz.

## Project Requirements
**Title**: Visualize Transformer Forward Pass on a Sample Sentence

**Objective**: Use HuggingFace to tokenize and pass sentence through a pre-trained transformer.

### Tasks Completed:
1. ✅ Install transformers and load 'bert-base-uncased'
2. ✅ Tokenize input: 'Transformers are amazing!'
3. ✅ Pass it through model and extract hidden states
4. ✅ Plot attention heads using BertViz
5. ✅ Document the shape of tensors and flow of data

## Installation

1. **Clone or navigate to the project directory**
   ```bash
   cd bert-visualization
   ```

2. **Create and activate virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Option 1: Run the main script
```bash
python main.py
```

### Option 2: Run the visualization directly
```bash
python bert_forward_pass.py
```

### Option 3: Use in Jupyter/IPython
```python
from bert_forward_pass import visualize_transformer_forward_pass
results = visualize_transformer_forward_pass()
```

## Expected Output

The script will:
1. Download the BERT model (440MB) on first run
2. Tokenize the sentence "Transformers are amazing!"
3. Perform forward pass through all 12 BERT layers
4. Display tensor shapes for all hidden states and attention weights
5. Generate BertViz attention visualization

### Sample Output:
```
=== Transformer Forward Pass Visualization ===

1. Loading BERT tokenizer and model...
✅ Model loaded successfully!

2. Tokenizing input sentence: 'Transformers are amazing!'
✅ Tokens: ['[CLS]', 'transformers', 'are', 'amazing', '!', '[SEP]']
✅ Input IDs shape: torch.Size([1, 6])
✅ Attention mask shape: torch.Size([1, 6])

3. Performing forward pass through BERT model...
✅ Forward pass completed!

4. Documenting tensor shapes and data flow:
   • Input sequence length: 6
   • Vocabulary size: 30522
   • Hidden size: 768
   • Number of layers: 12
   • Number of attention heads: 12
   • Intermediate size: 3072

   Hidden States Shapes:
   • Embeddings: torch.Size([1, 6, 768])
   • Layer 1: torch.Size([1, 6, 768])
   • Layer 2: torch.Size([1, 6, 768])
   ...

   Attention Weights Shapes:
   • Layer 1: torch.Size([1, 12, 6, 6])
   • Layer 2: torch.Size([1, 12, 6, 6])
   ...

✅ Tensor documentation completed!

5. Generating attention visualization with BertViz...
✅ Attention visualization generated!
```

## Project Structure

```
bert-visualization/
├── main.py                 # Main entry point
├── bert_forward_pass.py    # Core visualization logic
├── requirements.txt        # Python dependencies
├── README.md              # This file
└── venv/                  # Virtual environment
```

## Key Features

- **Complete BERT Pipeline**: From tokenization to visualization
- **Comprehensive Documentation**: Detailed tensor shape reporting
- **Attention Visualization**: Interactive BertViz plots
- **Error Handling**: Robust error handling and user feedback
- **Modular Design**: Easy to extend and modify

## Dependencies

- `transformers`: HuggingFace transformers library
- `torch`: PyTorch for tensor operations
- `bertviz`: Attention visualization library
- `numpy`: Numerical computing
- Other supporting libraries (see requirements.txt)

## Notes

- The BERT model (440MB) will be downloaded on first run
- BertViz visualizations work best in Jupyter notebooks or web interfaces
- The project demonstrates the complete data flow through a transformer model
- All tensor shapes and model configurations are documented for educational purposes

## Troubleshooting

1. **Model download issues**: Check internet connection
2. **Visualization not showing**: Try running in Jupyter notebook
3. **Memory issues**: The model requires ~1GB RAM
4. **Dependency conflicts**: Use the provided virtual environment

## License

This project is for educational purposes. The BERT model is licensed under Apache 2.0. 