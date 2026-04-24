import torch


class Evaluator:
    def __init__(self, model, vocab, device, criterion):
        self.model = model.to(device)
        self.vocab = vocab
        self.device = device
        self.criterion = criterion

    @torch.no_grad()
    def validate_one_epoch(self, val_loader, print_every=50):
        self.model.eval()
        total_loss = 0.0
        num_batches = len(val_loader)
        valid_batches = 0
        skipped_batches = 0

        print(f"[val] Starting validation with {num_batches} batches")

        for batch_idx, (images, captions) in enumerate(val_loader, start=1):
            if images is None or captions is None:
                skipped_batches += 1
                continue

            images = images.to(self.device)
            captions = captions.to(self.device)

            logits = self.model(images, captions)
            targets = captions[:, 1:]
            loss = self.criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))

            total_loss += loss.item()
            valid_batches += 1

            if batch_idx % print_every == 0 or batch_idx == 1 or batch_idx == num_batches:
                denom = max(valid_batches, 1)
                avg_loss = total_loss / denom
                pct = 100.0 * batch_idx / num_batches
                print(
                    f"[val] Batch {batch_idx}/{num_batches} "
                    f"({pct:.1f}%) - loss: {loss.item():.4f} - avg loss: {avg_loss:.4f}"
                )

        if skipped_batches > 0:
            print(f"[val] Skipped {skipped_batches} empty/corrupted batch(es)")

        if valid_batches == 0:
            raise RuntimeError("No valid validation batches were produced. Check dataset quality and paths.")

        return total_loss / valid_batches