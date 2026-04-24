import torch

from download.src.captioning.data.coco import load_coco_captions
from download.src.captioning.data.datasets import CaptionDataset
from download.src.captioning.data.transforms import get_train_transforms
from download.src.captioning.data.vocab import Vocabulary
from download.src.captioning.models.captioner import CaptioningModel
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence


def main():
    train_images_dir = "data/coco/train2014"
    train_annotations_path = "data/coco/annotations/captions_train2014.json"

    df = load_coco_captions(train_images_dir, train_annotations_path)

    vocab = Vocabulary(freq_threshold=5)
    vocab.build_vocab(df["caption"].tolist())

    dataset = CaptionDataset(df, vocab, transform=get_train_transforms())

    def collate_fn(batch):
        images = torch.stack([item[0] for item in batch])
        captions = pad_sequence(
            [item[1] for item in batch],
            batch_first=True,
            padding_value=vocab.stoi[vocab.pad_token],
        )
        return images, captions

    loader = DataLoader(dataset, batch_size=2, shuffle=True, collate_fn=collate_fn)
    images, captions = next(iter(loader))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CaptioningModel(vocab_size=len(vocab)).to(device)

    images = images.to(device)
    captions = captions.to(device)

    logits = model(images, captions)
    print("images shape:", images.shape)
    print("captions shape:", captions.shape)
    print("logits shape:", logits.shape)

    targets = captions[:, 1:]
    criterion = torch.nn.CrossEntropyLoss(ignore_index=vocab.stoi[vocab.pad_token])
    loss = criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
    print("loss:", loss.item())

    loss.backward()
    print("backward pass ok")


if __name__ == "__main__":
    main()