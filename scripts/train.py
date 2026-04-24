import os
import torch
from torch.utils.data import DataLoader

from download.src.captioning.data.coco import load_coco_captions
from download.src.captioning.data.datasets import CaptionDataset
from download.src.captioning.data.transforms import get_train_transforms, get_val_transforms
from download.src.captioning.data.vocab import Vocabulary
from download.src.captioning.models.captioner import CaptioningModel
from download.src.captioning.training.trainer import Trainer
from download.src.captioning.training.evaluator import Evaluator


def build_loader(df, vocab, transform, batch_size=8, shuffle=False):
    print(f"[build_loader] Building dataset with {len(df)} rows")
    dataset = CaptionDataset(
        dataframe=df,
        vocab=vocab,
        transform=transform,
    )

    def collate_fn(batch):
        images = torch.stack([item[0] for item in batch])
        captions = torch.nn.utils.rnn.pad_sequence(
            [item[1] for item in batch],
            batch_first=True,
            padding_value=vocab.stoi[vocab.pad_token],
        )
        return images, captions

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_fn,
    )
    print(f"[build_loader] Ready (batch_size={batch_size}, shuffle={shuffle})")
    return loader


def save_checkpoint(path, model, optimizer, epoch, train_loss, val_loss):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_loss": train_loss,
            "val_loss": val_loss,
        },
        path,
    )
    print(f"[checkpoint] Saved: {path}")


def main():
    batch_size = 8
    num_epochs = 1
    checkpoint_dir = "checkpoints"

    print("[main] Starting training script")

    train_images_dir = "data/coco/train2014"
    train_annotations_path = "data/coco/annotations/captions_train2014.json"

    val_images_dir = "data/coco/val2014"
    val_annotations_path = "data/coco/annotations/captions_val2014.json"

    print("[main] Loading training captions...")
    train_df = load_coco_captions(train_images_dir, train_annotations_path)
    print(f"[main] Train dataframe loaded: {len(train_df)} samples")

    print("[main] Loading validation captions...")
    val_df = load_coco_captions(val_images_dir, val_annotations_path)
    print(f"[main] Val dataframe loaded: {len(val_df)} samples")

    print("[main] Building vocabulary...")
    vocab = Vocabulary(freq_threshold=5)
    vocab.build_vocab(train_df["caption"].tolist())
    print(f"[main] Vocabulary size: {len(vocab)}")

    print("[main] Building train loader...")
    train_loader = build_loader(
        train_df,
        vocab,
        get_train_transforms(),
        batch_size=batch_size,
        shuffle=True,
    )

    print("[main] Building val loader...")
    val_loader = build_loader(
        val_df,
        vocab,
        get_val_transforms(),
        batch_size=batch_size,
        shuffle=False,
    )

    device = "cpu"
    print(f"[main] Using device: {device}")

    print("[main] Initializing model...")
    model = CaptioningModel(vocab_size=len(vocab))
    print("[main] Model ready")

    print("[main] Initializing trainer...")
    trainer = Trainer(model=model, vocab=vocab, device=device, lr=1e-4)

    print("[main] Initializing evaluator...")
    evaluator = Evaluator(model=model, vocab=vocab, device=device, criterion=trainer.criterion)

    print(f"[main] Starting training for {num_epochs} epoch(s)...")
    best_val_loss = float("inf")

    for epoch in range(num_epochs):
        print(f"[epoch {epoch+1}] Training...")
        train_loss = trainer.train_one_epoch(train_loader, print_every=100)

        print(f"[epoch {epoch+1}] Validation...")
        val_loss = evaluator.validate_one_epoch(val_loader, print_every=50)

        print(f"Epoch {epoch+1}/{num_epochs}")
        print(f"Train loss: {train_loss:.4f}")
        print(f"Val loss:   {val_loss:.4f}")

        last_path = os.path.join(checkpoint_dir, "last.pt")
        save_checkpoint(last_path, model, trainer.optimizer, epoch + 1, train_loss, val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_path = os.path.join(checkpoint_dir, "best.pt")
            save_checkpoint(best_path, model, trainer.optimizer, epoch + 1, train_loss, val_loss)

    print("[main] Done.")


if __name__ == "__main__":
    main()