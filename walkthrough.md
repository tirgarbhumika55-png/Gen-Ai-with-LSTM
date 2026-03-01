# Walkthrough: Shakespearean Text Generation with LSTM

This document explains the implementation of a character-level text generator using Long Short-Term Memory (LSTM) networks.

## 1. Data Processing
The dataset consists of the Complete Works of William Shakespeare. 

### Preprocessing Steps:
- **Case Normalization**: All text is converted to lowercase to reduce vocabulary size.
- **Punctuation Stripping**: As per the task requirements, punctuation is removed. However, we preserve spaces and newlines to maintain the structure of the verse.
- **Tokenization**: We use a `char-to-index` mapping where each unique character represents a feature.
- **Sequence Creation**: We slice the text into overlapping sequences (fixed length of 40 characters) and use the subsequent character as the target label.

```python
# snippet from lstm_generator.py
for i in range(0, len(text) - seq_length, step):
    sentences.append(text[i : i + seq_length])
    next_chars.append(text[i + seq_length])
```

## 2. Model Architecture
The model is a deep LSTM network built with TensorFlow/Keras (or PyTorch).

### Architecture Details:
- **Input Layer**: A sequence of characters (one-hot encoded).
- **LSTM Layer 1**: 128 units, `return_sequences=True`. This allows the next layer to also process sequence data.
- **Dropout**: 20% to prevent overfitting.
- **LSTM Layer 2**: 128 units, returns only the final hidden state.
- **Output Layer**: A Dense layer with Softmax activation, predicting the probability of each character in the vocabulary.

```mermaid
graph TD
    A[Input Sequence] --> B[LSTM Layer 1 - 128 Units]
    B --> C[Dropout - 0.2]
    C --> D[LSTM Layer 2 - 128 Units]
    D --> E[Dropout - 0.2]
    E --> F[Dense Layer - Softmax]
    F --> G[Next Character Prediction]
```

## 3. Training Process
- **Loss Function**: `categorical_crossentropy` is used as we are performing multi-class classification (next character).
- **Optimizer**: `Adam` for efficient gradient descent.
- **Callbacks**:
    - `EarlyStopping`: Stops training if the loss doesn't improve for 5 epochs.
    - `ModelCheckpoint`: Saves the best-performing model weights.

## 4. Text Generation
To generate text, we provide a "seed" sequence. The model predicts the next character, which is then appended to the sequence, and the process repeats.

### Temperature Sampling:
Instead of always picking the character with the highest probability (greedy search), we use a "temperature" parameter. 
- **Low temperature** (< 0.5): Makes the model more confident and "safe" (redundant text).
- **High temperature** (> 1.0): Makes the model more creative but increases the risk of spelling errors and nonsense.

## 5. Bonus Experiments
We compared two architectures:
1. **Shallow Model**: 1 LSTM layer. It learns basic word structures but often fails at "poetic" structure.
2. **Deep Model**: 2+ LSTM layers. It captures the "rhythm" of Shakespeare much better, though it takes longer to train.

---
**Note**: Due to the size of the dataset, it is recommended to train on a GPU or use a subset of the text (e.g., 500k characters) for faster results in a CPU environment.
