import torch


def create_optimizer(
    model,
    learning_rate=0.001
):

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=1e-4
    )

    return optimizer