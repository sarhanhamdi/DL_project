def average_loss(losses):
    """
    Compute the average loss from a list of batch losses.
    """
    if not losses:
        return 0.0
    return sum(losses) / len(losses)


def perplexity(loss_value):
    """
    Convert cross-entropy loss to perplexity.
    """
    import math
    return math.exp(loss_value)