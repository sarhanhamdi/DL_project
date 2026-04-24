import torch


class Trainer:
    def __init__(self, model, vocab, device, lr=1e-4):
        self.model = model.to(device)
        self.vocab = vocab
        self.device = device
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.criterion = torch.nn.CrossEntropyLoss(
            ignore_index=self.vocab.stoi[self.vocab.pad_token]
        )

    def train_one_epoch(self, train_loader, print_every=100):
        self.model.train()
        total_loss = 0.0
        num_batches = len(train_loader)
        valid_batches = 0
        skipped_batches = 0

        print(f"[train] Starting epoch with {num_batches} batches")

        for batch_idx, (images, captions) in enumerate(train_loader, start=1):
            if images is None or captions is None:
                skipped_batches += 1
                continue

            images = images.to(self.device)
            captions = captions.to(self.device)

            self.optimizer.zero_grad()
            logits = self.model(images, captions)

            targets = captions[:, 1:]
            loss = self.criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))

            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            valid_batches += 1

            if batch_idx % print_every == 0 or batch_idx == 1 or batch_idx == num_batches:
                denom = max(valid_batches, 1)
                avg_loss = total_loss / denom
                pct = 100.0 * batch_idx / num_batches
                print(
                    f"[train] Batch {batch_idx}/{num_batches} "
                    f"({pct:.1f}%) - loss: {loss.item():.4f} - avg loss: {avg_loss:.4f}"
                )

        if skipped_batches > 0:
            print(f"[train] Skipped {skipped_batches} empty/corrupted batch(es)")

        if valid_batches == 0:
            raise RuntimeError("No valid training batches were produced. Check dataset quality and paths.")

        return total_loss / valid_batches