import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image


def _resolve_device(model, device):
    if device is not None:
        return torch.device(device)
    return next(model.parameters()).device


@torch.no_grad()
def visualize_attention(model, image, vocab, device=None, figsize=(10, 10)):
    """
    Generate a caption and visualize attention weights over the image.

    Args:
        model: CaptioningModel
        image: PIL image or Tensor
        vocab: Vocabulary
        device: torch device
        figsize: figure size

    Returns:
        caption_text: generated caption
    """
    model.eval()
    device = _resolve_device(model, device)

    # If input is a PIL image, convert it to tensor using the model's encoder
    if isinstance(image, Image.Image):
        # This assumes the image has already been transformed elsewhere.
        raise ValueError("Pass a transformed image tensor, not a raw PIL image.")

    image_tensor = image.unsqueeze(0).to(device)
    features = model.encoder(image_tensor)

    hidden_state = torch.zeros(1, model.hidden_dim, device=device)
    cell_state = torch.zeros(1, model.hidden_dim, device=device)

    prev_word = torch.tensor([vocab.stoi[vocab.bos_token]], device=device)
    token_ids = []
    attn_maps = []

    for _ in range(20):
        logits, hidden_state, cell_state, attn_weights = model.decoder.forward_step(
            prev_word, features, hidden_state, cell_state
        )

        next_word = torch.argmax(logits, dim=-1)
        token_id = next_word.item()

        if token_id == vocab.stoi[vocab.eos_token]:
            break

        token_ids.append(token_id)
        attn_maps.append(attn_weights.squeeze(0).cpu().numpy())
        prev_word = next_word

    caption_text = vocab.decode(token_ids)

    # Plotting
    num_steps = len(attn_maps)
    fig, axes = plt.subplots(1, num_steps + 1, figsize=figsize)

    if num_steps == 0:
        axes = [axes]

    # Show original image in first panel
    img = image.detach().cpu()
    img = img.permute(1, 2, 0).numpy()
    img = np.clip(img, 0, 1)
    axes[0].imshow(img)
    axes[0].axis("off")
    axes[0].set_title("Image")

    # Show attention maps
    for i, attn in enumerate(attn_maps, start=1):
        attn = attn.reshape(int(np.sqrt(len(attn))), int(np.sqrt(len(attn))))
        axes[i].imshow(attn, cmap="viridis")
        axes[i].axis("off")
        axes[i].set_title(f"Step {i}")

    plt.suptitle(caption_text)
    plt.tight_layout()
    plt.show()

    return caption_text