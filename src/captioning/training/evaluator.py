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

        print(f"[val] Starting validation with {num_batches} batches")

        for batch_idx, (images, captions) in enumerate(val_loader, start=1):
            images = images.to(self.device)
            captions = captions.to(self.device)

            logits = self.model(images, captions)
            targets = captions[:, 1:]
            loss = self.criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))

            total_loss += loss.item()

            if batch_idx % print_every == 0 or batch_idx == 1 or batch_idx == num_batches:
                avg_loss = total_loss / batch_idx
                pct = 100.0 * batch_idx / num_batches
                print(
                    f"[val] Batch {batch_idx}/{num_batches} "
                    f"({pct:.1f}%) - loss: {loss.item():.4f} - avg loss: {avg_loss:.4f}"
                )

        return total_loss / num_batches