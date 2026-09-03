import torch

from model import TinyGPT


def test_tiny_gpt_shapes():
    vocab_size = 50
    max_seq_length = 8
    embedding_dimension = 16
    number_of_heads = 4

    model = TinyGPT(
        vocabulary_size=vocab_size,
        maximum_sequence_length=max_seq_length,
        embedding_dimension=embedding_dimension,
        number_of_heads=number_of_heads,
    )

    input_ids = torch.randint(
        0,
        vocab_size,
        (2, 5),
    )

    logits, attention_weights = model(input_ids)

    assert logits.shape == (2, 5, vocab_size)

    assert attention_weights.shape == (
        2,
        number_of_heads,
        5,
        5,
    )


def test_attention_rows_sum_to_one():
    model = TinyGPT(
        vocabulary_size=50,
        maximum_sequence_length=8,
        embedding_dimension=16,
        number_of_heads=4,
    )

    input_ids = torch.randint(0, 50, (2, 5))

    _, attention_weights = model(input_ids)

    row_sums = attention_weights.sum(dim=-1)

    assert torch.allclose(
        row_sums,
        torch.ones_like(row_sums),
        atol=1e-6,
    )


def test_causal_mask_blocks_future_tokens():
    model = TinyGPT(
        vocabulary_size=50,
        maximum_sequence_length=8,
        embedding_dimension=16,
        number_of_heads=4,
    )

    input_ids = torch.randint(0, 50, (2, 5))

    _, attention_weights = model(input_ids)

    sequence_length = input_ids.shape[1]

    for i in range(sequence_length):
        for j in range(i + 1, sequence_length):
            assert torch.allclose(
                attention_weights[:, :, i, j],
                torch.zeros_like(attention_weights[:, :, i, j]),
                atol=1e-6,
            )

if __name__ == "__main__":
    test_tiny_gpt_shapes()
    test_attention_rows_sum_to_one()
    test_causal_mask_blocks_future_tokens()

    print("All tests passed.")