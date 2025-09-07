# Ensure your virtual environment is active!
# Run this AFTER your training (Cells 1-7) has successfully completed
# and saved checkpoints to D:\Result.

from transformers import T5ForConditionalGeneration, AutoTokenizer
import torch
import os

# --- Step 10: Interactive Sentiment Prediction ---

print("--- Interactive Sentiment Prediction ---")
print("Enter a Konkani sentence to get its sentiment prediction.")
print("Type 'quit' or 'exit' to stop.")

# --- Model and Tokenizer Loading ---

# Directory where the training results were saved (on D: drive)
results_dir_d_drive = "D:\\Result" # Path to your new results folder on D: drive

# Path to the specific checkpoint you want to load from the D: drive
# *** IMPORTANT: Replace "checkpoint-1350" with the actual checkpoint folder name
# *** created by your training run in D:\Result (e.g., "checkpoint-4050")
checkpoint_folder_name = "checkpoint-1350" # <-- Ensure this matches the actual folder name!
checkpoint_path = os.path.join(results_dir_d_drive, checkpoint_folder_name)

print(f"Attempting to load model from: {checkpoint_path}")

try:
    # Load tokenizer from the base model ID (usually safe unless tokenizer was modified)
    model_id = "rahular/varta-t5" # Correct base model ID
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    print("Tokenizer loaded successfully.")

    # Load the fine-tuned model
    finetuned_model = T5ForConditionalGeneration.from_pretrained(checkpoint_path)
    print("Fine-tuned model loaded successfully.")

    # Ensure model is on the CPU and in eval mode
    device = 'cpu' # Using CPU as per your environment
    finetuned_model.to(device)
    finetuned_model.eval()
    print(f"Model moved to {device} and set to eval mode.")

    # --- Prediction Function ---
    # (Copied from previous inference cells - it needs access to tokenizer and finetuned_model)
    def predict_sentiment(sentence):
        input_text = f"sentiment: {sentence}"
        inputs = tokenizer(input_text, return_tensors="pt", max_length=128, truncation=True, padding="max_length")
        inputs = {key: tensor.to(device) for key, tensor in inputs.items()}

        with torch.no_grad():
             outputs = finetuned_model.generate(
                 input_ids=inputs["input_ids"],
                 attention_mask=inputs["attention_mask"],
                 max_new_tokens=8, # Should be enough for sentiment labels (Positive/Negative/Neutral)
                 num_beams=4,       # Beam search width
                 early_stopping=True, # Stop generation when all beams have finished
                 # decoder_start_token_id=tokenizer.pad_token_id # Optional T5 setting
                 # pad_token_id=tokenizer.pad_token_id # Optional T5 setting
             )

        prediction = tokenizer.decode(outputs[0], skip_special_tokens=True)
        return prediction.strip()

    # --- Interactive Loop ---
    print("\nReady for input.")
    while True:
        # Get input from the user
        user_input = input("Enter Konkani sentence ('quit' to exit): ")

        # Check if the user wants to exit
        if user_input.lower() in ['quit', 'exit']:
            print("Exiting interactive prediction.")
            break # Exit the while loop

        # Handle empty input
        if not user_input.strip():
            print("Please enter a sentence.")
            continue # Go to the next iteration of the loop

        # Get prediction and print
        try:
            predicted_sentiment = predict_sentiment(user_input)
            print(f"Predicted Sentiment: '{predicted_sentiment}'")
        except Exception as e:
            print(f"An error occurred during prediction: {e}")
            # Optional: Print traceback for prediction errors
            # import traceback
            # traceback.print_exc()


except Exception as e:
    print(f"\nError during model loading. Interactive prediction cannot start: {e}")
    print(f"Please ensure the checkpoint path is correct ({checkpoint_path}) and the directory contains the model files.")
    print("Also ensure Cell 2 (tokenizer loading) and Cell 4 (model loading for training) were run successfully before this cell.")
    # Optional: Print traceback for loading errors
    # import traceback
    # traceback.print_exc()

print("\n--- Interactive Testing Complete ---")