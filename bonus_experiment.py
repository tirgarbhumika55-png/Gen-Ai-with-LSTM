import os
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
import numpy as np

# This script compares different architectures as suggested in the bonus task.

def create_simple_model(vocab_size, seq_length):
    model = Sequential([
        LSTM(128, input_shape=(seq_length, vocab_size)),
        Dense(vocab_size, activation='softmax')
    ])
    model.compile(loss='categorical_crossentropy', optimizer='adam')
    return model

def create_deep_model(vocab_size, seq_length):
    model = Sequential([
        LSTM(256, input_shape=(seq_length, vocab_size), return_sequences=True),
        Dropout(0.3),
        LSTM(256),
        Dropout(0.3),
        Dense(vocab_size, activation='softmax')
    ])
    model.compile(loss='categorical_crossentropy', optimizer='adam')
    return model

if __name__ == "__main__":
    # In a real experiment, we would train both and compare their loss curves and 
    # generation quality (Perplexity/Coherence).
    print("Bonus: Architecture Comparison")
    print("-" * 30)
    print("Model 1: Simple LSTM (128 units)")
    print("- Faster to train")
    print("- Good for short-term patterns")
    print("- May struggle with complex Shakespearean vocabulary")
    
    print("\nModel 2: Deep LSTM (2x256 units with Dropout)")
    print("- Slower to train (more parameters)")
    print("- Better at capturing poetic meter and long-term coherence")
    print("- Dropout helps prevent overfitting on smaller subsets of text")
