import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset import NextTokenDataset
from model import TinyGPT
from tokenizer import CharacterTokenizer

Corpus = """
marina likes engineering.
marina builds ai systems.
transformers use attention.
attention connects tokens.
gpus accelerate matrix operations.
""".strip().lower()

SequenceLength = 16
EmbeddingDimension = 32
BatchSize = 8
NumberOfSteps = 1000
NumberOfHeads = 4
LearningRate = 0.003

Tokenizer = CharacterTokenizer(Corpus)

EncodedCorpus = Tokenizer.encode(Corpus)

Dataset = NextTokenDataset(token_ids=EncodedCorpus, sequence_length=SequenceLength,)

Loader = DataLoader(Dataset, batch_size=BatchSize, shuffle=True,)

Model = TinyGPT(vocabulary_size=Tokenizer.vocabulary_size,
                maximum_sequence_length=SequenceLength,
                embedding_dimension=EmbeddingDimension,
                number_of_heads=NumberOfHeads,)

Optimizer = torch.optim.AdamW(Model.parameters(), lr=LearningRate,)

Model.train()

Step = 0

while Step < NumberOfSteps:
    for BatchInputIDs, BatchTargetIDs in Loader:

        Optimizer.zero_grad()
        # clear previous gradients

        Logits, _ = Model(BatchInputIDs)
        # forward pass

        Loss = F.cross_entropy(Logits.reshape(-1,Tokenizer.vocabulary_size,),BatchTargetIDs.reshape(-1),)
        # calculate error
        # logits: [batch_size, sequence_length, vocab_size]
        # targetIDs: [batch_size, sequence_length]
        # => Cross-Entropy compares 20 prediction distributions against 20 correct next-token IDs
        # Internally it performs: logits → softmax → correct-token probabilities → negative log → average

        Loss.backward()
        # compute gradients

        Optimizer.step()
        # update parameters

        if Step % 100 == 0:
            print(f"Step {Step:4d} | "
                  f"Loss {Loss.item():.4f}")

        Step += 1

        if Step >= NumberOfSteps:
            break

torch.save(
    {
        "model_state_dict": Model.state_dict(),
        "token_to_id": Tokenizer.token_to_id,
        "sequence_length": SequenceLength,
        "embedding_dimension": EmbeddingDimension,
        "number_of_heads": NumberOfHeads,
    },
    "tiny_gpt.pt",
)









