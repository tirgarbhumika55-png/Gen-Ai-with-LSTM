import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Embedding, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import string
import os

def load_data(file_path, limit=500000):
    """
    Loads text data from a file and returns a subset.
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        text = f.read()
    return text[:limit]

def preprocess_text(text):
    """
    Converts text to lowercase and removes punctuation.
    """
    text = text.lower()
    # Keeping basic punctuation like spaces and newlines is essential for text generation
    # but the prompt asks to remove punctuation. I will follow instructions and remove 
    # most punctuation but keep newlines/spaces for structure.
    printable = set(string.printable)
    text = "".join(filter(lambda x: x in printable, text))
    
    # Remove specific punctuation as per task
    punctuation_to_remove = string.punctuation.replace(" ", "").replace("\n", "")
    table = str.maketrans('', '', punctuation_to_remove)
    text = text.translate(table)
    
    return text

def prepare_sequences(text, seq_length=100, step=3):
    """
    Creates sequences of characters and the corresponding next character.
    """
    chars = sorted(list(set(text)))
    char_to_idx = {c: i for i, c in enumerate(chars)}
    idx_to_char = {i: c for i, c in enumerate(chars)}
    
    vocab_size = len(chars)
    print(f"Vocabulary structure: {vocab_size} unique characters")

    sentences = []
    next_chars = []
    for i in range(0, len(text) - seq_length, step):
        sentences.append(text[i : i + seq_length])
        next_chars.append(text[i + seq_length])
    
    print(f"Number of sequences: {len(sentences)}")

    # Vectorization
    X = np.zeros((len(sentences), seq_length, vocab_size), dtype=np.bool_)
    y = np.zeros((len(sentences), vocab_size), dtype=np.bool_)
    
    for i, sentence in enumerate(sentences):
        for t, char in enumerate(sentence):
            X[i, t, char_to_idx[char]] = 1
        y[i, char_to_idx[next_chars[i]]] = 1
        
    return X, y, char_to_idx, idx_to_char, vocab_size

def build_model(vocab_size, seq_length):
    """
    Builds the LSTM model.
    """
    model = Sequential([
        LSTM(128, input_shape=(seq_length, vocab_size), return_sequences=True),
        Dropout(0.2),
        LSTM(128),
        Dropout(0.2),
        Dense(vocab_size, activation='softmax')
    ])
    
    model.compile(loss='categorical_crossentropy', optimizer='adam')
    return model

def sample(preds, temperature=1.0):
    """
    Helper function to sample an index from a probability array.
    """
    preds = np.asarray(preds).astype('float64')
    preds = np.log(preds + 1e-7) / temperature # Added epsilon to avoid log(0)
    exp_preds = np.exp(preds)
    preds = exp_preds / np.sum(exp_preds)
    probas = np.random.multinomial(1, preds, 1)
    return np.argmax(probas)

def generate_text(model, seed_text, char_to_idx, idx_to_char, seq_length, num_chars=400, temperature=0.5):
    """
    Generates text using the trained model.
    """
    generated = seed_text
    print(f"--- Generating with seed: \"{seed_text}\"")
    
    for i in range(num_chars):
        # Format input
        x_pred = np.zeros((1, seq_length, len(char_to_idx)))
        for t, char in enumerate(seed_text):
            if char in char_to_idx:
                x_pred[0, t, char_to_idx[char]] = 1.
        
        # Predict
        preds = model.predict(x_pred, verbose=0)[0]
        next_index = sample(preds, temperature)
        next_char = idx_to_char[next_index]
        
        generated += next_char
        seed_text = seed_text[1:] + next_char
        
    return generated

if __name__ == "__main__":
    # Parameters
    SEQ_LENGTH = 40
    STEP = 3
    LIMIT = 200000 # Reduced for faster training during demonstration
    FILE_PATH = "shakespeare.txt"
    
    if not os.path.exists(FILE_PATH):
        print(f"Error: {FILE_PATH} not found. Please run download_data.py first.")
    else:
        # Load and preprocess
        print("Loading data...")
        raw_text = load_data(FILE_PATH, limit=LIMIT)
        print("Preprocessing...")
        clean_text = preprocess_text(raw_text)
        
        # Prepare sequences
        print("Preparing sequences...")
        X, y, char_to_idx, idx_to_char, vocab_size = prepare_sequences(clean_text, SEQ_LENGTH, STEP)
        
        # Build model
        print("Building model...")
        model = build_model(vocab_size, SEQ_LENGTH)
        model.summary()
        
        # Training
        print("Starting training...")
        # Small number of epochs for the sake of the task, ideally more are needed
        EPOCHS = 20
        BATCH_SIZE = 128
        
        checkpoint = ModelCheckpoint("best_model.h5", monitor='loss', verbose=1, save_best_only=True, mode='min')
        early_stop = EarlyStopping(monitor='loss', patience=5)
        
        model.fit(X, y, batch_size=BATCH_SIZE, epochs=EPOCHS, callbacks=[checkpoint, early_stop])
        
        # Generation
        print("\n--- GENERATING TEXT ---")
        start_index = np.random.randint(0, len(clean_text) - SEQ_LENGTH - 1)
        seed = clean_text[start_index : start_index + SEQ_LENGTH]
        
        generated_output = generate_text(model, seed, char_to_idx, idx_to_char, SEQ_LENGTH, num_chars=300)
        print("\nGenerated Text:")
        print(generated_output)
        
        with open("generated_samples.txt", "w") as f:
            f.write("Generated Sample:\n")
            f.write(generated_output)
