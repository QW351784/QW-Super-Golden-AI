"""数据管线。

- SyntheticTokenDataset：CPU 可跑的合成序列，用来验证训练循环。
- PackedTokenDataset：把 token 二进制(.bin) 当成 memmap，按 seq_len 切块。
- 多模态样本会预留 image/audio 占位 token，形状与 config_tiny 对齐。

这里没有搬九家的私有数据；只搬“数据怎么喂”的接口。
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import DataLoader, Dataset


class SyntheticTokenDataset(Dataset):
    def __init__(
        self,
        vocab_size: int = 256,
        seq_len: int = 32,
        size: int = 1024,
        modulus: int = 64,
        seed: int = 0,
        multimodal: bool = False,
        image_token_id: int = 250,
        audio_token_id: int = 251,
        image_size: int = 16,
        mel_bins: int = 16,
        mel_frames: int = 40,
    ):
        self.vocab_size = int(vocab_size)
        self.seq_len = int(seq_len)
        self.size = int(size)
        self.modulus = max(2, min(int(modulus), self.vocab_size))
        self.seed = int(seed)
        self.multimodal = bool(multimodal)
        self.image_token_id = int(image_token_id)
        self.audio_token_id = int(audio_token_id)
        self.image_size = int(image_size)
        self.mel_bins = int(mel_bins)
        self.mel_frames = int(mel_frames)

    def __len__(self):
        return self.size

    def __getitem__(self, index: int):
        g = torch.Generator().manual_seed(self.seed + int(index) * 7919)
        start = torch.randint(0, self.modulus, (1,), generator=g).item()
        ids = torch.tensor([(start + i) % self.modulus for i in range(self.seq_len)], dtype=torch.long)
        item = {"input_ids": ids, "labels": ids.clone()}
        if self.multimodal and self.seq_len >= 16:
            ids = ids.clone()
            ids[2:6] = self.image_token_id
            ids[6:16] = self.audio_token_id
            item["input_ids"] = ids
            item["labels"] = ids.clone()
            item["pixel_values"] = torch.randn(3, self.image_size, self.image_size, generator=g)
            item["audio_values"] = torch.randn(self.mel_bins, self.mel_frames, generator=g)
        return item


class PackedTokenDataset(Dataset):
    """读取 uint16/uint32 的 token 二进制文件，按 seq_len+1 切块。"""

    def __init__(self, path: str, seq_len: int = 2048, dtype: str = "uint16"):
        import numpy as np

        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        self.seq_len = int(seq_len)
        self.dtype = np.dtype(dtype)
        self.tokens = np.memmap(self.path, dtype=self.dtype, mode="r")
        self.stride = self.seq_len + 1
        self.n = len(self.tokens) // self.stride
        if self.n <= 0:
            raise ValueError("token file is smaller than one sequence")

    def __len__(self):
        return self.n

    def __getitem__(self, index: int):
        start = int(index) * self.stride
        chunk = torch.as_tensor(self.tokens[start : start + self.stride].astype("int64"))
        return {"input_ids": chunk[:-1], "labels": chunk[1:]}


def make_dataloader(dataset: Dataset, batch_size: int = 4, shuffle: bool = True, num_workers: int = 0):
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=bool(shuffle),
        num_workers=int(num_workers),
        drop_last=True,
        pin_memory=False,
    )
