import torch
from torch.utils.data import Dataset

class NextTokenDataset(Dataset):
    def __init__(self, token_ids:list[int], sequence_length:int):
        self.token_ids = torch.tensor(token_ids, dtype=torch.long,)
        self.sequence_length = sequence_length

    def __len__(self) -> int:
        return len(self.token_ids) - self.sequence_length

    def __getitem__(self, index: int,) -> tuple[torch.Tensor, torch.Tensor]:
        InputIDs = self.token_ids[index: index + self.sequence_length]
        TargetIDs = self.token_ids[index + 1: index + self.sequence_length + 1]
        return InputIDs, TargetIDs