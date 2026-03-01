import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import string
import os

# PyTorch implementation of the LSTM text generator

def load_data(file_path, limit=100000):
    if not os.path.exists(file_path):
        return ""
    with open(file_path, 'r', encoding='utf-8') as f:
        text = f.read()
    return text[:limit]

def preprocess_text(text):
    text = text.lower()
    printable = set(string.printable)
    text = "".join(filter(lambda x: x in printable, text))
    punctuation_to_remove = string.punctuation.replace(" ", "").replace("\n", "")
    table = str.maketrans('', '', punctuation_to_remove)
    text = text.translate(table)
    return text

class LSTMModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_layers):
        super(LSTMModel, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, vocab_size)
    
    def forward(self, x, hidden):
        x = self.embedding(x)
        out, hidden = self.lstm(x, hidden)
        out = self.fc(out[:, -1, :])
        return out, hidden

def prepare_data(text, seq_length=40):
    chars = sorted(list(set(text)))
    char_to_idx = {c: i for i, c in enumerate(chars)}
    idx_to_char = {i: c for i, c in enumerate(chars)}
    vocab_size = len(chars)
    
    X = []
    y = []
    for i in range(0, len(text) - seq_length):
        X.append([char_to_idx[c] for c in text[i : i + seq_length]])
        y.append(char_to_idx[text[i + seq_length]])
    
    return torch.tensor(X), torch.tensor(y), char_to_idx, idx_to_char, vocab_size

def generate_text(model, seed_text, char_to_idx, idx_to_char, seq_length, num_chars=300, temperature=0.6):
    model.eval()
    generated = seed_text
    input_seq = torch.tensor([char_to_idx[c] for c in seed_text]).unsqueeze(0)
    
    hidden = None
    with torch.no_grad():
        for _ in range(num_chars):
            output, hidden = model(input_seq, hidden)
            
            # Apply Temperature Scaling
            # Divide logits by temperature: 
            # < 1.0 = more confident/readable
            # > 1.0 = more creative/nonsense
            output = output / temperature
            prob = torch.softmax(output, dim=1).data
            
            char_idx = torch.multinomial(prob, 1).item()
            
            next_char = idx_to_char[char_idx]
            generated += next_char
            
            # Update input sequence
            new_char_tensor = torch.tensor([[char_idx]])
            input_seq = torch.cat((input_seq[:, 1:], new_char_tensor), dim=1)
            
    return generated

if __name__ == "__main__":
    FILE_PATH = "shakespeare.txt"
    # Adjusted limit to 65,000 for a perfect balance of speed and vocab richness
    text = load_data(FILE_PATH, limit=65000)
    text = preprocess_text(text)
    
    if text:
        seq_length = 40
        actual_content_start = 30000
        training_text = text[actual_content_start:]
        
        X, y, char_to_idx, idx_to_char, vocab_size = prepare_data(training_text, seq_length)
        
        # Keep 256 units for deep learning
        model = LSTMModel(vocab_size, embedding_dim=64, hidden_dim=256, num_layers=2)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        
        print(f"Training high-quality model on {len(X)} sequences...")
        num_epochs = 5
        for epoch in range(num_epochs):
            model.train()
            epoch_loss = 0
            for i in range(0, len(X), 128):
                inputs = X[i : i + 128]
                targets = y[i : i + 128]
                
                optimizer.zero_grad()
                output, _ = model(inputs, None)
                loss = criterion(output, targets)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
            
            avg_loss = epoch_loss / (len(X) / 128)
            print(f"Epoch {epoch+1}/{num_epochs} | Avg Loss: {avg_loss:.4f}")
        
        torch.save(model.state_dict(), "shakespeare_lstm_v2.pth")
        print("\nTraining completed! Final model saved as shakespeare_lstm_v2.pth")
        
        start_idx = np.random.randint(0, len(training_text) - seq_length)
        seed = training_text[start_idx : start_idx + seq_length]
        
        print("\n--- GENERATED TEXT (Temperature: 0.6) ---")
        # Using 0.6 for perfect balance of creativity and spelling
        print(generate_text(model, seed, char_to_idx, idx_to_char, seq_length, temperature=0.6))
