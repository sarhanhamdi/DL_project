import torch


def _resolve_device(model, device):
    if device is not None:
        return torch.device(device)
    return next(model.parameters()).device


@torch.no_grad()
def beam_search_decode(model, image, vocab, beam_size=3, max_len=20, device=None):
    """
    Generate a caption using beam search.

    Args:
        model: CaptioningModel
        image: Tensor of shape (3, H, W)
        vocab: Vocabulary
        beam_size: number of beams to keep
        max_len: maximum caption length
        device: torch device

    Returns:
        best_caption_text: decoded caption string
        best_token_ids: list of token ids
    """
    model.eval()
    device = _resolve_device(model, device)
    image = image.unsqueeze(0).to(device)

    features = model.encoder(image)

    bos_idx = vocab.stoi[vocab.bos_token]
    eos_idx = vocab.stoi[vocab.eos_token]

    hidden_state = torch.zeros(1, model.hidden_dim, device=device)
    cell_state = torch.zeros(1, model.hidden_dim, device=device)

    beams = [
        {
            "tokens": [bos_idx],
            "log_prob": 0.0,
            "hidden_state": hidden_state,
            "cell_state": cell_state,
            "prev_word": torch.tensor([bos_idx], device=device),
            "done": False,
        }
    ]

    for _ in range(max_len):
        new_beams = []

        for beam in beams:
            if beam["done"]:
                new_beams.append(beam)
                continue

            logits, next_hidden, next_cell, _ = model.decoder.forward_step(
                beam["prev_word"],
                features,
                beam["hidden_state"],
                beam["cell_state"],
            )

            log_probs = torch.log_softmax(logits, dim=-1)
            top_log_probs, top_indices = torch.topk(log_probs, beam_size, dim=-1)

            for score, idx in zip(top_log_probs[0], top_indices[0]):
                token_id = idx.item()
                tokens = beam["tokens"] + [token_id]
                done = token_id == eos_idx

                new_beams.append(
                    {
                        "tokens": tokens,
                        "log_prob": beam["log_prob"] + score.item(),
                        "hidden_state": next_hidden.clone(),
                        "cell_state": next_cell.clone(),
                        "prev_word": torch.tensor([token_id], device=device),
                        "done": done,
                    }
                )

        new_beams = sorted(new_beams, key=lambda x: x["log_prob"], reverse=True)[:beam_size]
        beams = new_beams

        if all(beam["done"] for beam in beams):
            break

    best_beam = max(beams, key=lambda x: x["log_prob"])
    token_ids = [t for t in best_beam["tokens"] if t not in {bos_idx, eos_idx}]
    caption_text = vocab.decode(token_ids)

    return caption_text, token_ids