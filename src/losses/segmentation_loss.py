import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):

    def __init__(self, num_classes=5, smooth=1e-6):

        super().__init__()

        self.num_classes = num_classes
        self.smooth = smooth

    def forward(self, logits, targets):

        # Convert logits into probabilities
        probabilities = F.softmax(
            logits,
            dim=1
        )

        # One-hot encode target masks
        targets_one_hot = F.one_hot(
            targets,
            num_classes=self.num_classes
        )

        # Rearrange:
        # [B, H, W, C]
        # →
        # [B, C, H, W]

        targets_one_hot = targets_one_hot.permute(
            0, 3, 1, 2
        )

        targets_one_hot = targets_one_hot.float()

        # Calculate Dice score for each class

        intersection = (
            probabilities * targets_one_hot
        ).sum(
            dim=(0, 2, 3)
        )

        denominator = (
            probabilities + targets_one_hot
        ).sum(
            dim=(0, 2, 3)
        )

        dice = (
            2.0 * intersection + self.smooth
        ) / (
            denominator + self.smooth
        )

        # Average Dice loss
        dice_loss = 1.0 - dice.mean()

        return dice_loss


class CombinedLoss(nn.Module):

    def __init__(
        self,
        class_weights,
        num_classes=5,
        dice_weight=0.5
    ):

        super().__init__()

        self.cross_entropy = nn.CrossEntropyLoss(
            weight=class_weights
        )

        self.dice_loss = DiceLoss(
            num_classes=num_classes
        )

        self.dice_weight = dice_weight

    def forward(self, logits, targets):

        ce_loss = self.cross_entropy(
            logits,
            targets
        )

        dice_loss = self.dice_loss(
            logits,
            targets
        )

        total_loss = (
            (1 - self.dice_weight) * ce_loss
            +
            self.dice_weight * dice_loss
        )

        return total_loss