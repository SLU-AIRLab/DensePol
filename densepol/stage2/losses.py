from __future__ import annotations

import torch
import torch.nn.functional as F

from densepol.stage1.metrics import decoded_components


def _reflect_box_blur(value: torch.Tensor, window: int) -> torch.Tensor:
    if window < 1 or window % 2 == 0:
        raise ValueError("window must be a positive odd integer")
    padding = window // 2
    padded = F.pad(value, (padding, padding, padding, padding), mode="reflect")
    return F.avg_pool2d(padded, window, stride=1)


def dolp_ssim_loss(prediction: torch.Tensor, target: torch.Tensor, window: int = 11) -> torch.Tensor:
    """Differentiable local SSIM loss on decoded DoLP in [0,1]."""
    pred = ((prediction[:, :1] + 1.0) * 0.5).clamp(0.0, 1.0).float()
    truth = ((target[:, :1] + 1.0) * 0.5).clamp(0.0, 1.0).float()
    mean_p = _reflect_box_blur(pred, window)
    mean_t = _reflect_box_blur(truth, window)
    var_p = _reflect_box_blur(pred * pred, window) - mean_p.square()
    var_t = _reflect_box_blur(truth * truth, window) - mean_t.square()
    covariance = _reflect_box_blur(pred * truth, window) - mean_p * mean_t
    c1, c2 = 0.01**2, 0.03**2
    score = ((2 * mean_p * mean_t + c1) * (2 * covariance + c2)) / (
        (mean_p.square() + mean_t.square() + c1) * (var_p + var_t + c2)
    ).clamp_min(1e-8)
    return (1.0 - score.clamp(-1.0, 1.0)).mean()


def dolp_charbonnier_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    epsilon: float = 1e-3,
) -> torch.Tensor:
    """Robust decoded-DoLP reconstruction loss with zero at an exact match."""
    pred, _, _ = decoded_components(prediction)
    truth, _, _ = decoded_components(target)
    difference = pred.float() - truth.float()
    return (torch.sqrt(difference.square() + epsilon**2) - epsilon).mean()


def dolp_multiscale_l1_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    scales: tuple[int, ...] = (2, 4),
) -> torch.Tensor:
    """Low/mid-frequency DoLP reconstruction, insensitive to pixel-phase grids."""
    pred, _, _ = decoded_components(prediction)
    truth, _, _ = decoded_components(target)
    losses = []
    for scale in scales:
        pooled_pred = F.avg_pool2d(pred[:, None].float(), scale, stride=scale)
        pooled_truth = F.avg_pool2d(truth[:, None].float(), scale, stride=scale)
        losses.append(F.l1_loss(pooled_pred, pooled_truth))
    return torch.stack(losses).mean()


def dolp_multiscale_gradient_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    scales: tuple[int, ...] = (2, 4),
) -> torch.Tensor:
    """Match structural gradients after averaging away 2x2 sensor phase."""
    pred, _, _ = decoded_components(prediction)
    truth, _, _ = decoded_components(target)
    losses = []
    for scale in scales:
        pooled_pred = F.avg_pool2d(pred[:, None].float(), scale, stride=scale)
        pooled_truth = F.avg_pool2d(truth[:, None].float(), scale, stride=scale)
        pred_dx = pooled_pred[..., :, 1:] - pooled_pred[..., :, :-1]
        truth_dx = pooled_truth[..., :, 1:] - pooled_truth[..., :, :-1]
        pred_dy = pooled_pred[..., 1:, :] - pooled_pred[..., :-1, :]
        truth_dy = pooled_truth[..., 1:, :] - pooled_truth[..., :-1, :]
        losses.append(
            F.l1_loss(pred_dx, truth_dx) + F.l1_loss(pred_dy, truth_dy)
        )
    return torch.stack(losses).mean()


def smooth_region_correction_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    base: torch.Tensor,
    window: int = 9,
    edge_scale: float = 0.02,
) -> torch.Tensor:
    """Suppress high-frequency correction energy away from true DoLP edges."""
    if edge_scale <= 0:
        raise ValueError("edge_scale must be positive")
    pred, _, _ = decoded_components(prediction)
    truth, _, _ = decoded_components(target)
    coarse, _, _ = decoded_components(base)
    pred = pred[:, None].float()
    truth = truth[:, None].float()
    coarse = coarse[:, None].float()

    low_truth = _reflect_box_blur(truth, window)
    gradient_x = F.pad(
        (low_truth[..., :, 1:] - low_truth[..., :, :-1]).abs(),
        (0, 1, 0, 0),
        mode="replicate",
    )
    gradient_y = F.pad(
        (low_truth[..., 1:, :] - low_truth[..., :-1, :]).abs(),
        (0, 0, 0, 1),
        mode="replicate",
    )
    smooth_weight = torch.exp(
        -(gradient_x + gradient_y) / float(edge_scale)
    ).detach()
    correction = pred - coarse
    high_frequency = correction - _reflect_box_blur(correction, window)
    return (
        high_frequency.abs() * smooth_weight
    ).sum() / smooth_weight.sum().clamp_min(1.0)


def no_degradation_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    base: torch.Tensor,
    dolp_mask_threshold: float = 0.05,
) -> torch.Tensor:
    """Penalize local corrections only when they are worse than the frozen base."""
    pred_dolp, pred_unit, _ = decoded_components(prediction)
    target_dolp, target_unit, _ = decoded_components(target)
    base_dolp, base_unit, _ = decoded_components(base)
    pred_dolp_error = (pred_dolp - target_dolp).abs()
    base_dolp_error = (base_dolp - target_dolp).abs()
    dolp_regret = F.relu(pred_dolp_error - base_dolp_error).mean()
    pred_angle_error = 1.0 - (pred_unit * target_unit).sum(dim=1).clamp(-1.0, 1.0)
    base_angle_error = 1.0 - (base_unit * target_unit).sum(dim=1).clamp(-1.0, 1.0)
    reliability = (target_dolp / max(float(dolp_mask_threshold), 1e-6)).clamp(0.0, 1.0)
    angle_regret = (
        F.relu(pred_angle_error - base_angle_error) * reliability
    ).sum() / reliability.sum().clamp_min(1.0)
    return dolp_regret + angle_regret
