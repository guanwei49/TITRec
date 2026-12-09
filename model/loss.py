import torch
from torch import nn
import torch.nn.functional as F


class KLDivergenceLoss(nn.Module):
    """
    基于 soft label 的 KL 散度损失模块。
    """

    def __init__(self, lambda_weight=2):
        """
        lambda_weight: Control the weight decay of index positions, the greater the lambda_weight, the more severe the weight decay
        """
        super(KLDivergenceLoss, self).__init__()
        self.lambda_weight = lambda_weight

    def forward(self, logits, targets, target_times, target_ratings, last_input_time):
        """
        计算 KL 散度损失。
        :param logits: 模型输出的 logits，形状为 (batch_size, num_classes)
        :param targets:  future k interacted items  (batch_size, k)
        :param target_times: timestamps  of future k interactions, (batch_size, k)
        :param target_ratings: ratings of future k interactions (batch_size, k)
        :param last_input_time: timestamp of the last interaction in each input sequence, (batch_size,)
        :return: KL 散度损失标量
        """

        batch_size = logits.shape[0]
        num_classes = logits.shape[-1]
        device = logits.device

        mask = targets > 0

        delta_t = target_times - last_input_time.to(
            device=target_times.device,
            dtype=target_times.dtype,
        ).unsqueeze(1)

        # seconds → days
        delta_t = delta_t / 86400.0

        delta_t = torch.log1p(
            delta_t.clamp_min(0.0)
        ) + torch.arange(targets.shape[1], device=device)

        # 计算索引权重（位置靠后的，且交互时间越远的类别权重更小）
        time_weights = torch.exp(
            -self.lambda_weight * delta_t
        )

        rating_weights = target_ratings.float()

        weights = (
                time_weights
                * rating_weights
                * mask.float()
        )

        # normalize into probability distribution
        weights = (
                weights /
                weights.sum(
                    dim=1,
                    keepdim=True
                ).clamp_min(1e-12)
        )

        soft_probs = torch.zeros(
            (batch_size, num_classes),
            device=device,
            dtype=logits.dtype
        )

        soft_probs.scatter_add_(
            dim=1,
            index=targets,
            src=weights.to(logits.dtype)
        )

        log_probs = F.log_softmax(logits, dim=-1)
        if logits.dim() == 3:
            # Per-target logits are conditioned on that target's own timestamp.
            # Weighted cross entropy is equivalent to the previous soft-label KL
            # when all target positions share one logit vector, and supports distinct
            # time-conditioned predictions for each future target.
            target_log_probs = log_probs.gather(
                dim=2, index=targets.unsqueeze(-1)
            ).squeeze(-1)
            loss = -(weights.to(logits.dtype) * target_log_probs).sum() / batch_size
        else:
            loss = F.kl_div(log_probs, soft_probs, reduction='batchmean')
        return loss


# Example usage
if __name__ == "__main__":
    batch_size = 2
    num_classes = 50

    # Simulated model output logits
    pred = torch.randn(batch_size, num_classes, requires_grad=True)

    # Generate soft labels (assumed to be pre-processed)
    targets = torch.tensor([[1, 25, 14, 0, 0], [1, 4, 1, 10, 30]], dtype=torch.long)

    target_times = torch.tensor([[86400, 86400 * 2, 86400 * 14, 0, 0], [86400, 86400, 86400, 86400 * 20, 86400 * 50]],
                                dtype=torch.long)

    target_ratings = torch.tensor([[5, 5, 4, 0, 0], [5, 5, 1, 3, 5]], dtype=torch.long)
    last_input_time = torch.tensor([0, 0], dtype=torch.long)
    # targets = torch.tensor([[1], [2]],dtype = torch.long)

    # Initialize loss function
    loss_fn = KLDivergenceLoss(lambda_weight=2)

    # Compute loss
    loss = loss_fn(pred, targets, target_times, target_ratings, last_input_time)
    print("Soft Label KL Loss:", loss.item())

