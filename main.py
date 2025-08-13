#!/usr/bin/env python3
"""
Main entry point for the BERT Visualization Project
Hands-On Project: Visualize Transformer Forward Pass on a Sample Sentence
"""

from bert_forward_pass import visualize_transformer_forward_pass

def main():
    """
    Main function to run the transformer visualization project
    """
    print("🚀 Starting BERT Visualization Project")
    print("=" * 50)
    
    try:
        # Run the complete transformer visualization
        results = visualize_transformer_forward_pass()
        
        print("\n🎉 Project completed successfully!")
        print("=" * 50)
        
        # Optional: You can access the results for further analysis
        # print(f"Number of tokens: {len(results['tokens'])}")
        # print(f"Number of attention layers: {len(results['attentions'])}")
        
    except Exception as e:
        print(f"❌ Error running the project: {e}")
        print("Please check your dependencies and try again.")

if __name__ == '__main__':
    main()
