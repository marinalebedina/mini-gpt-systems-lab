import torch
import torch.nn as nn
import math
import torch.nn.functional as F

class TinyGPT(nn.Module):
    def __init__(self, vocabulary_size:int, maximum_sequence_length:int, embedding_dimension:int, number_of_heads:int):
        super().__init__()
        self.token_embeddings = nn.Embedding(vocabulary_size, embedding_dimension)
        self.position_embeddings = nn.Embedding(maximum_sequence_length, embedding_dimension)
        self.block = TransformerBlock(embedding_dimension=embedding_dimension,
                                      hidden_dimension=embedding_dimension*4,
                                      number_of_heads=number_of_heads)
        self.outputprojection = nn.Linear(embedding_dimension, vocabulary_size)

    def forward(self, input_ids:torch.Tensor) -> torch.Tensor:

        batch_size, sequence_length = input_ids.shape

        position_ids = torch.arange(sequence_length, dtype=torch.long, device=input_ids.device)
        # creates [0,1,2,3...] where its length = sequence_length

        token_embeddings = self.token_embeddings(input_ids) # [batch_size, max_seq_length, embed_dim]

        position_embeddings = self.position_embeddings(position_ids) # [max_seq_length, embed_dim]

        X = token_embeddings + position_embeddings
        # PyTorch broadcasts that across all 4 batch examples when we add for X =>
        # X = [batch_size, max_seq_length, embed_dim] = [4,5,8]

        BlockOutput, AttentionWeights = self.block(X)

        logits = self.outputprojection(BlockOutput) # [4, 5, vocabulary_size]
        # Every position now has one raw score for every possible character.
        # These raw scores are called logits.
        # They are not probabilities yet.
        # For example, logits[0,0] contains the vocabulary scores for: "What character should come after the first visible token in the first training example?"

        return logits, AttentionWeights

class MultiHeadAttention(nn.Module):
    def __init__(self,
                 embedding_dimension:int,
                 number_of_heads:int):
        super().__init__()

        if embedding_dimension % number_of_heads != 0:
            raise ValueError("Embedding dimension must be divisible by the number of heads")

        self.embedding_dimension = embedding_dimension
        self.number_of_heads = number_of_heads

        self.head_dimension = embedding_dimension // number_of_heads

        self.WQ = nn.Linear(
            embedding_dimension,
            embedding_dimension,
            bias=False,
        )

        self.WK = nn.Linear(
            embedding_dimension,
            embedding_dimension,
            bias=False,
        )

        self.WV = nn.Linear(
            embedding_dimension,
            embedding_dimension,
            bias=False,
        )

        self.WO = nn.Linear(
            embedding_dimension,
            embedding_dimension,
            bias=False,
        )

    def split_heads(self, X: torch.Tensor) -> torch.Tensor:
        batch_size, sequence_length, _ = X.shape

        return X.reshape(
            batch_size,
            sequence_length,
            self.number_of_heads,
            self.head_dimension,
        ).transpose(1, 2)

    def forward(self, X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:

        batch_size, sequence_length, _ = X.shape

        Q = self.split_heads(self.WQ(X))
        K = self.split_heads(self.WK(X))
        V = self.split_heads(self.WV(X))

        Scores = Q @ K.transpose(-2, -1)
        # [batch_size, number_of_heads, sequence_length, sequence_length]
        # Q: [B, H, S, D]
        # Kᵀ: [B, H, D, S]
        # Q @ Kᵀ → [B, H, S, S]

        Scores = Scores / math.sqrt(self.head_dimension)

        sequence_length = X.shape[1]

        CausalMask = torch.triu(torch.ones(sequence_length, sequence_length, dtype=torch.bool, device=X.device), diagonal=1)

        MaskedScores = Scores.masked_fill(CausalMask, float("-inf"),)

        AttentionWeights = torch.softmax(MaskedScores, dim=-1)

        Context = AttentionWeights @ V
        # AttentionWeights [batch, heads, seq, head_dim]

        Context = Context.transpose(1, 2).contiguous()
        # [batch, seq, embedding_dim]

        Context = Context.reshape(batch_size, sequence_length, self.embedding_dimension,)
        # [batch, seq, embedding_dim]

        Output = self.WO(Context)

        return Output, AttentionWeights


class CausalSelfAttention(nn.Module):
    def __init__(self, embedding_dimension:int):
        super().__init__()
        self.embedding_dimension = embedding_dimension

        self.WQ = nn.Linear(embedding_dimension, embedding_dimension, bias=False) #[8,8]
        self.WK = nn.Linear(embedding_dimension, embedding_dimension, bias=False)
        self.WV = nn.Linear(embedding_dimension, embedding_dimension, bias=False)

        self.WO = nn.Linear(embedding_dimension, embedding_dimension, bias=False)

    def forward(self, X:torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        Q = self.WQ(X) #[4,5,8]
        K = self.WK(X)
        V = self.WV(X)

        Scores = Q @ K.transpose(-2, -1)
        # [4, 5, 8] @ [4, 8, 5] = [4, 5, 5]
        # each of the 4 examples get its own 5x5 relationship matrix

        Scores = Scores / math.sqrt(self.embedding_dimension)

        sequence_length = X.shape[1]

        CausalMask = torch.triu(torch.ones(sequence_length, sequence_length, dtype=torch.bool, device=X.device), diagonal=1)

        MaskedScores = Scores.masked_fill(CausalMask, float("-inf"),)

        AttentionWeights = torch.softmax(MaskedScores, dim=-1)

        Context = AttentionWeights @ V
        # [4, 5, 5] @ [4, 5, 8] = [4, 5, 8]
        # Each token now has a contextual vector

        AttentionOutput = self.WO(Context)

        return AttentionOutput, AttentionWeights

class FeedForward(nn.Module):
    def __init__(self, embedding_dimension:int, hidden_dimension:int):
        super().__init__()
        self.expand = nn.Linear(embedding_dimension, hidden_dimension)
        self.contract = nn.Linear(hidden_dimension, embedding_dimension)

    def forward(self, X:torch.Tensor) -> torch.Tensor:
        # Each token is processed independently. The batch and sequence dimensions remain unchanged.
        Hidden = self.expand(X) # [4,5,8] -> [4,5,32]
        Activated = F.gelu(Hidden)
        FFNOutput = self.contract(Activated) # [4,5,32] -> [4,5,8]

        return FFNOutput

class TransformerBlock(nn.Module):
    def __init__(self, embedding_dimension:int, hidden_dimension:int, number_of_heads:int):
        super().__init__()
        self.attention = MultiHeadAttention(embedding_dimension, number_of_heads)
        self.layer_norm1 = nn.LayerNorm(embedding_dimension)
        self.feed_forward = FeedForward(embedding_dimension, hidden_dimension)
        self.layer_norm2 = nn.LayerNorm(embedding_dimension)

    def forward(self, X:torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:

        AttentionOutput, AttentionWeights = self.attention(X)
        # tokens exchange information

        ResidualOutput1 = X + AttentionOutput
        # keep the original representation and add contextual information

        NormalizedOutput1 = self.layer_norm1(ResidualOutput1)
        # normalize every token’s feature vector independently

        FFNOutput = self.feed_forward(NormalizedOutput1)
        # each token transforms its own contextual representation

        ResidualOutput2 = NormalizedOutput1 + FFNOutput
        # preserve the representation and add the FFN’s contribution

        BlockOutput2 = self.layer_norm2(ResidualOutput2)
        # normalize before sending the result onward

        return BlockOutput2, AttentionWeights





















