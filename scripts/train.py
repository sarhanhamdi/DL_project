import os
from pathlib import Path
from argparse import ArgumentParser
import torch
from torch.utils.data import DataLoader

from captioning.data.coco import load_coco_captions
from captioning.data.datasets import CaptionDataset
from captioning.data.transforms import get_train_transforms, get_val_transforms
from captioning.data.vocab import Vocabulary
from captioning.models.captioner import CaptioningModel
from captioning.training.trainer import Trainer
from captioning.training.evaluator import Evaluator


def parse_args():
    parser = ArgumentParser(description="Train captioning model")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--freq-threshold", type=int, default=5)
    parser.add_argument("--train-limit", type=int, default=None)
    parser.add_argument("--val-limit", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--train-print-every", type=int, default=100)
    parser.add_argument("--val-print-every", type=int, default=50)
    parser.add_argument("--checkpoint-dir", default="checkpoints")

    parser.add_argument("--train-images-dir", default="data/coco/train2014")
    parser.add_argument("--train-annotations-path", default="data/coco/annotations/captions_train2014.json")
    parser.add_argument("--val-images-dir", default="data/coco/val2014")
    parser.add_argument("--val-annotations-path", default="data/coco/annotations/captions_val2014.json")
    return parser.parse_args()


def build_loader(df, vocab, transform, batch_size=8, shuffle=False, num_workers=0):
    print(f"[build_loader] Building dataset with {len(df)} rows")
    dataset = CaptionDataset(
        dataframe=df,
        vocab=vocab,
        transform=transform,
    )

    def collate_fn(batch):
        valid_items = [item for item in batch if item is not None]
        if not valid_items:
            return None, None

        images = torch.stack([item[0] for item in valid_items])
        captions = torch.nn.utils.rnn.pad_sequence(
            [item[1] for item in valid_items],
            batch_first=True,
            padding_value=vocab.stoi[vocab.pad_token],
        )
        return images, captions

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_fn,
        num_workers=num_workers,
    )
    print(
        f"[build_loader] Ready (batch_size={batch_size}, shuffle={shuffle}, num_workers={num_workers})"
    )
    return loader


def save_checkpoint(path, model, optimizer, epoch, train_loss, val_loss, vocab):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_loss": train_loss,
            "val_loss": val_loss,
            "model_hparams": {
                "vocab_size": model.vocab_size,
                "embed_dim": model.embed_dim,
                "hidden_dim": model.hidden_dim,
            },
        },
        path,
    )
    print(f"[checkpoint] Saved: {path}")
    vocab_path = Path(path).with_name("vocab.json")
    vocab.save(vocab_path)
    print(f"[checkpoint] Saved vocab: {vocab_path}")


def main():
    args = parse_args()
    batch_size = args.batch_size
    num_epochs = args.num_epochs
    checkpoint_dir = args.checkpoint_dir

    print("[main] Starting training script")

    train_images_dir = args.train_images_dir
    train_annotations_path = args.train_annotations_path

    val_images_dir = args.val_images_dir
    val_annotations_path = args.val_annotations_path

    print("[main] Loading training captions...")
    train_df = load_coco_captions(train_images_dir, train_annotations_path)
    print(f"[main] Train dataframe loaded: {len(train_df)} samples")

    print("[main] Loading validation captions...")
    val_df = load_coco_captions(val_images_dir, val_annotations_path)
    print(f"[main] Val dataframe loaded: {len(val_df)} samples")

    if args.train_limit is not None:
        train_df = train_df.head(args.train_limit).reset_index(drop=True)
        print(f"[main] Train subset enabled: {len(train_df)} samples")

    if args.val_limit is not None:
        val_df = val_df.head(args.val_limit).reset_index(drop=True)
        print(f"[main] Val subset enabled: {len(val_df)} samples")

    print("[main] Building vocabulary...")
    vocab = Vocabulary(freq_threshold=args.freq_threshold)
    vocab.build_vocab(train_df["caption"].tolist())
    print(f"[main] Vocabulary size: {len(vocab)}")

    print("[main] Building train loader...")
    train_loader = build_loader(
        train_df,
        vocab,
        get_train_transforms(),
        batch_size=batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )

    print("[main] Building val loader...")
    val_loader = build_loader(
        val_df,
        vocab,
        get_val_transforms(),
        batch_size=batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[main] Using device: {device}")

    print("[main] Initializing model...")
    model = CaptioningModel(vocab_size=len(vocab))
    print("[main] Model ready")

    print("[main] Initializing trainer...")
    trainer = Trainer(model=model, vocab=vocab, device=device, lr=args.lr)

    print("[main] Initializing evaluator...")
    evaluator = Evaluator(model=model, vocab=vocab, device=device, criterion=trainer.criterion)

    print(f"[main] Starting training for {num_epochs} epoch(s)...")
    best_val_loss = float("inf")

    for epoch in range(num_epochs):
        print(f"[epoch {epoch+1}] Training...")
        train_loss = trainer.train_one_epoch(train_loader, print_every=args.train_print_every)

        print(f"[epoch {epoch+1}] Validation...")
        val_loss = evaluator.validate_one_epoch(val_loader, print_every=args.val_print_every)

        print(f"Epoch {epoch+1}/{num_epochs}")
        print(f"Train loss: {train_loss:.4f}")
        print(f"Val loss:   {val_loss:.4f}")

        last_path = os.path.join(checkpoint_dir, "last.pt")
        save_checkpoint(last_path, model, trainer.optimizer, epoch + 1, train_loss, val_loss, vocab)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_path = os.path.join(checkpoint_dir, "best.pt")
            save_checkpoint(best_path, model, trainer.optimizer, epoch + 1, train_loss, val_loss, vocab)

    print("[main] Done.")


if __name__ == "__main__":
    main()