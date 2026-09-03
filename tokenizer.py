class CharacterTokenizer:
    def __init__(self, text:str):
        unique_characters = sorted(set(text))

        self.token_to_id = {character: token_id for token_id, character in enumerate(unique_characters)}

        self.id_to_token = {token_id: character for character, token_id in self.token_to_id.items()}

        # Why use self.?
        # Because these mappings must remain available after __init__ finishes.
        # Without self, they would only be local variables and disappear after object creation.
        # With self, the tokenizer object permanently owns them

    def encode(self, text:str) -> list[int]:
        return [self.token_to_id[character] for character in text]

    def decode(self, token_ids: list[int]) -> str:
        return "".join(self.id_to_token[token_id] for token_id in token_ids)

    @property
    def vocabulary_size(self) -> int:
        return len(self.token_to_id)

    @classmethod
    def from_mapping(cls, token_to_id: dict[str, int]) -> 'CharacterTokenizer':

        tokenizer = cls.__new__(cls)
        # creates an empty CharacterTokenizer object without calling __init__
        # That matters because __init__ expects raw text and would rebuild the mapping.
        # We do not want that. We want to restore the saved mapping exactly.

        tokenizer.token_to_id = token_to_id

        tokenizer.id_to_token = {token_id: token for token, token_id in token_to_id.items()}

        return tokenizer














