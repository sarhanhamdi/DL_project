import torch


from download.src.captioning.models.captioner import CaptioningModel

def test_captioner_forward_shape():
    vocab_size = 100
    model = CaptioningModel(vocab_size=vocab_size)

    images = torch.randn(2, 3, 224, 224)
    captions = torch.randint(0, vocab_size, (2, 10))

    logits = model(images, captions)

    assert logits.shape == (2, 9, vocab_size)