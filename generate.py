import torch
import torch.nn.functional as F

from model import TinyGPT
from tokenizer import CharacterTokenizer

Checkpoint = torch.load("tiny_gpt.pt", map_location="cpu",)

# reconstruct the tokenizer
Tokenizer = CharacterTokenizer.from_mapping(Checkpoint["token_to_id"])

# then reconstruct the model architecture
Model = TinyGPT(vocabulary_size=Tokenizer.vocabulary_size,
                maximum_sequence_length=Checkpoint["sequence_length"],
                embedding_dimension=Checkpoint["embedding_dimension"],
                number_of_heads=Checkpoint["number_of_heads"],
                )

# load the trained parameters
Model.load_state_dict(Checkpoint["model_state_dict"])

# switch to evaluation mode
Model.eval()

def generate(model: TinyGPT,
             tokenizer: CharacterTokenizer,
             prompt: str,
             maximum_new_tokens: int,
             maximum_sequence_length: int,
             temperature: float = 1.0,
             top_k: int | None = None,
             ) -> str:

    generated_ids = tokenizer.encode(prompt)
    # tokenizer converts into character IDs

    for _ in range(maximum_new_tokens):
        context_ids = generated_ids[-maximum_sequence_length:]
        # keep only the most recent seq_len tokens

        input_ids = torch.tensor([context_ids],dtype=torch.long,)
        # convert the list into a tensor, [context_ids] bc batch_size is 1

        # no grad bc we are generating, not training
        with torch.no_grad():
            logits, _ = model(input_ids)

        next_token_logits = logits[0, -1]
        # select only the final position: 0 - the 1st and only batch, -1 - final sequence position
        # result shape = [voc_size] - one score per possible next character

        if temperature <= 0:
            raise ValueError('temperature must be positive')

        scaled_logits = next_token_logits / temperature

        if top_k is not None:
            if top_k < 1:
                raise ValueError("top_k must be positive.")

            effective_top_k = min(top_k, tokenizer.vocabulary_size)

            top_values, _ = torch.topk(scaled_logits, k=effective_top_k)

            cutoff = top_values[-1]

            scaled_logits = scaled_logits.masked_fill(scaled_logits < cutoff, float("-inf"),)

        probabilities = F.softmax(scaled_logits, dim=-1)

        # next_token_id = torch.argmax(probabilities).item()
        # greedy decoding (often produces repetitive output)
        # .item() converts the one-value Torch tensor into an ordinary Python integer

        next_token_id = torch.multinomial(probabilities, 1).item()

        generated_ids.append(next_token_id)

    return tokenizer.decode(generated_ids)

# GeneratedText = generate(
#     model=Model,
#     tokenizer=Tokenizer,
#     prompt="marina",
#     maximum_new_tokens=100,
#     maximum_sequence_length=Checkpoint['sequence_length'],
#     temperature=0.5,
#     top_k=5,
# )
# print(GeneratedText)

# temperature < 1 → safer, more deterministic
# temperature = 1 → unchanged distribution
# temperature > 1 → more diverse, more random

# When top_k=None, you allow sampling from all X characters in the vocabulary

settings = [
    (0.3, None),
    (0.8, None),
    (1.5, None),
    (0.8, 3),
    (0.8, 5),
    (0.8, 10),
]

for temperature, top_k in settings:
    generated_text = generate(
        model=Model,
        tokenizer=Tokenizer,
        prompt="marina",
        maximum_new_tokens=100,
        maximum_sequence_length=Checkpoint["sequence_length"],
        temperature=temperature,
        top_k=top_k,
    )

    print(
        f"\nTemperature={temperature}, "
        f"top_k={top_k}"
    )
    print(generated_text)
