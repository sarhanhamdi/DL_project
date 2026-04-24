import torch


def _resolve_device(model, device):
    if device is not None:
        return torch.device(device)
    return next(model.parameters()).device


@torch.no_grad()
def greedy_decode(model, image, vocab, max_len=20, device=None):
    """
    Generate one caption with greedy decoding.

    Args:
        model: CaptioningModel
        image: Tensor of shape (3, H, W)
        vocab: Vocabulary
        max_len: maximum caption length
        device: torch device

    Returns:
        caption_text: decoded string
        token_ids: list of generated token ids
    """
    model.eval()
    device = _resolve_device(model, device)
    image = image.unsqueeze(0).to(device)

    features = model.encoder(image)

    hidden_state = torch.zeros(1, model.hidden_dim, device=device)
    cell_state = torch.zeros(1, model.hidden_dim, device=device)

    prev_word = torch.tensor([vocab.stoi[vocab.bos_token]], device=device)
    token_ids = []

    for _ in range(max_len):
        logits, hidden_state, cell_state, _ = model.decoder.forward_step(
            prev_word, features, hidden_state, cell_state
        )
        next_word = torch.argmax(logits, dim=-1)

        token_id = next_word.item()
        if token_id == vocab.stoi[vocab.eos_token]:
            break

        token_ids.append(token_id)
        prev_word = next_word

    caption_text = vocab.decode(token_ids)
    return caption_text, token_ids