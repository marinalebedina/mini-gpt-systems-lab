# Mini GPT Systems Lab

A small character-level GPT-style language model built from scratch in PyTorch.

The goal of this project was to understand the mechanics behind transformer language models by implementing the core components directly rather than relying on a pre-built transformer library.

## What I Built

The model implements:

- Character-level tokenization
- Next-token prediction dataset
- Token embeddings
- Positional embeddings
- Query, Key, and Value projections
- Multi-head causal self-attention
- Causal masking
- Residual connections
- Layer normalization
- Feed-forward neural network
- Transformer block
- Vocabulary projection
- Autoregressive text generation
- Temperature sampling
- Top-k sampling

## Architecture

```text
Token IDs
    │
    ▼
Token Embeddings
    +
Position Embeddings
    │
    ▼
Multi-Head Causal Self-Attention
    │
    ├── Residual Connection
    ▼
LayerNorm
    │
    ▼
Feed-Forward Network
    │
    ├── Residual Connection
    ▼
LayerNorm
    │
    ▼
Linear Vocabulary Projection
    │
    ▼
Next-Token Logits
```

## Multi-Head Attention

Given an input representation:

```text
X: [batch, sequence, embedding_dimension]
```

the model learns separate Query, Key, and Value projections:

```text
Q = WQ(X)
K = WK(X)
V = WV(X)
```

The embedding dimension is split across multiple attention heads.

For example, with:

```text
embedding_dimension = 32
number_of_heads = 4
```

each head has:

```text
head_dimension = 32 / 4 = 8
```

Therefore:

```text
X               [batch, 16, 32]

Q, K, V         [batch, 4, 16, 8]

Q @ Kᵀ          [batch, 4, 16, 16]

Attention       [batch, 4, 16, 16]

Context         [batch, 4, 16, 8]

Combined        [batch, 16, 32]
```

Each attention head can learn a different representation of relationships between tokens.

## Causal Attention

The model uses a causal mask so that a token cannot attend to future tokens.

Conceptually:

```text
             Tokens visible

             t1  t2  t3  t4  t5

token 1      ✓   X   X   X   X
token 2      ✓   ✓   X   X   X
token 3      ✓   ✓   ✓   X   X
token 4      ✓   ✓   ✓   ✓   X
token 5      ✓   ✓   ✓   ✓   ✓
```

This allows the model to perform autoregressive next-token prediction without seeing future information.

## Training

The model is trained using next-character prediction.

For each sequence:

```text
Input:   marina likes engineerin
Target:  arina likes engineering
```

The model produces vocabulary logits for every sequence position:

```text
[batch, sequence, vocabulary_size]
```

Cross-entropy loss compares those predictions with the actual next-token IDs.

The optimizer used is AdamW.

Example training configuration:

```text
Sequence length:       16
Embedding dimension:   32
Attention heads:       4
Batch size:            8
Training steps:        1000
Learning rate:         0.003
```

On the small demonstration corpus, training loss decreased approximately from:

```text
Step    0 | Loss 3.4136
Step  100 | Loss 1.0752
Step  200 | Loss 0.5308
Step  300 | Loss 0.3122
Step  400 | Loss 0.1884
Step  600 | Loss 0.1524
Step  800 | Loss 0.1085
```

Because the training corpus is intentionally tiny, this primarily demonstrates that the transformer architecture can learn and reproduce its training distribution rather than general language ability.

## Autoregressive Generation

Generation starts with a prompt and repeatedly predicts one additional character:

```text
prompt
   ↓
model
   ↓
next-token logits
   ↓
temperature scaling
   ↓
optional top-k filtering
   ↓
softmax
   ↓
sample next token
   ↓
append token
   ↓
repeat
```

The generation code supports both temperature and top-k sampling.

### Temperature

Lower temperatures make the output distribution more concentrated:

```text
temperature < 1   → more deterministic
temperature = 1   → original distribution
temperature > 1   → more diverse/random
```

### Top-k

Top-k sampling restricts sampling to the `k` highest-scoring tokens.

For example:

```text
top_k = 3
```

means that only the three highest-scoring next-character candidates can be sampled.

## Example Output

With moderate temperature and restrictive top-k sampling, the model generates coherent sequences resembling its training distribution:

```text
marina likes engineering.
marina builds ai systems.
transformers use attention.
attention connects tokens.
```

At higher temperatures, generation becomes more diverse but also produces malformed character sequences, demonstrating the tradeoff between probability concentration and sampling diversity.

## Project Structure

```text
mini-gpt-systems-lab/
│
├── dataset.py       # Next-token training dataset
├── tokenizer.py     # Character-level tokenizer
├── model.py         # Attention, transformer block, and TinyGPT
├── train.py         # Training loop and checkpoint creation
├── generate.py      # Autoregressive text generation
├── test.py          # Architecture and attention tests
├── .gitignore
└── README.md
```

## Running the Project

Install PyTorch:

```bash
pip install torch
```

Train the model:

```bash
python train.py
```

This creates a local model checkpoint:

```text
tiny_gpt.pt
```

Generate text:

```bash
python generate.py
```

Run the tests:

```bash
python test.py
```

## What This Project Demonstrates

This project was built as a systems-level exercise to understand how GPT-style transformers work internally.

In particular, it helped explore:

- how token representations flow through a transformer
- how Query, Key, and Value matrices produce attention
- why attention scores have shape `[sequence, sequence]`
- how causal masking prevents information leakage from future tokens
- how multiple attention heads operate in parallel
- how residual connections preserve representations
- how feed-forward layers transform contextual token representations
- how next-token cross-entropy training works
- how autoregressive inference differs from training
- how temperature and top-k affect generation

## Limitations

This is intentionally a minimal educational implementation.

It uses:

- a very small character-level corpus
- one transformer block
- a small embedding dimension
- no large-scale pretraining
- no production inference optimizations

As a result, the model primarily memorizes and recombines patterns from the training corpus.

The purpose is not to compete with production language models, but to make the core transformer mechanics concrete and inspectable.
