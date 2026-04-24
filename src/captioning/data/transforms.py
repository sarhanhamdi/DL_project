import torchvision.transforms as T


def get_train_transforms(image_size=224):
    """
    Training transforms for image captioning.

    These match the usual CNN input pipeline:
    - resize / crop
    - convert to tensor
    - normalize with ImageNet stats
    """
    return T.Compose(
        [
            T.Resize((image_size, image_size)),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )


def get_val_transforms(image_size=224):
    """
    Evaluation transforms for image captioning.
    """
    return T.Compose(
        [
            T.Resize((image_size, image_size)),
            T.ToTensor(),
            T.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )