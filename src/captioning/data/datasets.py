from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset


class CaptionDataset(Dataset):
    """
    Dataset for image captioning.

    Expected dataframe columns:
    - image_path: path to the image file
    - caption: caption text
    """

    def __init__(self, dataframe, vocab, transform=None):
        self.dataframe = dataframe.reset_index(drop=True)
        self.vocab = vocab
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        row = self.dataframe.iloc[idx]

        image_path = Path(row["image_path"])
        caption = row["caption"]

        image = Image.open(image_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)

        caption_ids = self.vocab.numericalize(caption)
        caption_ids = torch.tensor(caption_ids, dtype=torch.long)

        return image, caption_ids