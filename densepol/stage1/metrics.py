from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.to(dtype=values.dtype)
    return (values * mask).sum() / mask.sum().clamp_min(1.0)


def _weighted_mean(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    weights = weights.to(dtype=values.dtype)
    return (values * weights).sum() / weights.sum().clamp_min(1.0)


def decoded_components(
    encoded_rgb: torch.Tensor,
    target_representation: str = "circular",
) -> tuple[torch.Tensor, ...]:
    """Decode DoLP, doubled-angle direction, and vector magnitude."""
    if target_representation not in {"circular", "normalized_stokes"}:
        raise ValueError(
            f"Unknown target_representation={target_representation!r}"
        )
    dolp = ((encoded_rgb[:, 0] + 1.0) * 0.5).clamp(0.0, 1.0)
    vector = encoded_rgb[:, 1:3]
    magnitude = torch.linalg.vector_norm(vector, dim=1).clamp_min(1e-6)
    unit_vector = vector / magnitude[:, None]
    return dolp, unit_vector, magnitude


def finite_difference_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred_dx = prediction[..., :, 1:] - prediction[..., :, :-1]
    target_dx = target[..., :, 1:] - target[..., :, :-1]
    pred_dy = prediction[..., 1:, :] - prediction[..., :-1, :]
    target_dy = target[..., 1:, :] - target[..., :-1, :]
    return F.l1_loss(pred_dx, target_dx) + F.l1_loss(pred_dy, target_dy)


def reliability_weighted_gradient_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    reliability: torch.Tensor,
) -> torch.Tensor:
    """Match legacy channel scaling while weighting only angle gradients."""
    pred_dolp_dx = prediction[:, :1, :, 1:] - prediction[:, :1, :, :-1]
    target_dolp_dx = target[:, :1, :, 1:] - target[:, :1, :, :-1]
    pred_dolp_dy = prediction[:, :1, 1:, :] - prediction[:, :1, :-1, :]
    target_dolp_dy = target[:, :1, 1:, :] - target[:, :1, :-1, :]
    pred_dx = prediction[:, 1:, :, 1:] - prediction[:, 1:, :, :-1]
    target_dx = target[:, 1:, :, 1:] - target[:, 1:, :, :-1]
    pred_dy = prediction[:, 1:, 1:, :] - prediction[:, 1:, :-1, :]
    target_dy = target[:, 1:, 1:, :] - target[:, 1:, :-1, :]
    weight_dx = torch.minimum(reliability[:, :, 1:], reliability[:, :, :-1])
    weight_dy = torch.minimum(reliability[:, 1:, :], reliability[:, :-1, :])
    vector_dx = (pred_dx - target_dx).abs().mean(dim=1)
    vector_dy = (pred_dy - target_dy).abs().mean(dim=1)
    dolp_dx = F.l1_loss(pred_dolp_dx, target_dolp_dx)
    dolp_dy = F.l1_loss(pred_dolp_dy, target_dolp_dy)
    # Each vector term is already averaged over its two channels. Weighting it
    # by two and dividing by three preserves the legacy three-channel mean.
    loss_dx = (dolp_dx + 2.0 * _weighted_mean(vector_dx, weight_dx)) / 3.0
    loss_dy = (dolp_dy + 2.0 * _weighted_mean(vector_dy, weight_dy)) / 3.0
    return loss_dx + loss_dy


def polarization_losses(
    prediction: torch.Tensor,
    target: torch.Tensor,
    dolp_mask_threshold: float = 0.05,
    loss_mode: str = "legacy",
    target_representation: str = "circular",
) -> dict[str, torch.Tensor]:
    """Differentiable losses for circular or normalized-Stokes targets."""
    if loss_mode not in {"legacy", "dolp_weighted"}:
        raise ValueError(f"Unknown loss_mode={loss_mode!r}")
    if target_representation == "normalized_stokes" and loss_mode != "legacy":
        raise ValueError(
            "normalized_stokes already magnitude-weights its angle channels; "
            "use loss_mode='legacy'"
        )
    pred_dolp, pred_unit, pred_magnitude = decoded_components(
        prediction, target_representation
    )
    target_dolp, target_unit, _ = decoded_components(
        target, target_representation
    )
    mask = target_dolp > dolp_mask_threshold

    dot = (pred_unit * target_unit).sum(dim=1).clamp(-1.0, 1.0)
    circular = 1.0 - dot  # 1-cos(2*dAoLP), no wrap discontinuity

    if target_representation == "normalized_stokes":
        mse = F.mse_loss(prediction.float(), target.float())
        angular = _masked_mean(circular.float(), mask)
        # q^2+u^2=rho^2 for physically consistent normalized linear Stokes.
        unit = (pred_magnitude.float() - pred_dolp.float()).abs().mean()
        gradient = finite_difference_loss(prediction.float(), target.float())
    elif loss_mode == "legacy":
        mse = F.mse_loss(prediction.float(), target.float())
        angular = _masked_mean(circular.float(), mask)
        unit = (pred_magnitude.float() - 1.0).abs().mean()
        gradient = finite_difference_loss(prediction.float(), target.float())
    else:
        # AoLP is physically unstable as DoLP approaches zero. Weight only the
        # angle-channel reconstruction terms by reference DoLP; the explicit
        # angular mask and unit-vector constraint remain identical to legacy.
        reliability = target_dolp.clamp(0.0, 1.0)
        dolp_mse = F.mse_loss(prediction[:, 0].float(), target[:, 0].float())
        vector_mse = (prediction[:, 1:].float() - target[:, 1:].float()).square().mean(dim=1)
        mse = (dolp_mse + 2.0 * _weighted_mean(vector_mse, reliability)) / 3.0
        angular = _masked_mean(circular.float(), mask)
        unit = (pred_magnitude.float() - 1.0).abs().mean()
        gradient = reliability_weighted_gradient_loss(
            prediction.float(), target.float(), reliability
        )

    return {
        "mse": mse,
        "dolp_l1": F.l1_loss(pred_dolp.float(), target_dolp.float()),
        "angular": angular,
        "unit": unit,
        "gradient": gradient,
    }


@torch.no_grad()
def polarization_metrics(
    prediction: torch.Tensor,
    target: torch.Tensor,
    dolp_mask_threshold: float = 0.05,
    target_representation: str = "circular",
) -> dict[str, torch.Tensor]:
    pred_dolp, pred_unit, _ = decoded_components(
        prediction.float(), target_representation
    )
    target_dolp, target_unit, _ = decoded_components(
        target.float(), target_representation
    )
    dot = (pred_unit * target_unit).sum(dim=1).clamp(-1.0, 1.0)
    # The vector is at twice AoLP, hence the factor 1/2.
    error_deg = 0.5 * torch.acos(dot) * (180.0 / math.pi)
    mask = target_dolp > dolp_mask_threshold
    dolp_mse = F.mse_loss(pred_dolp, target_dolp)
    psnr = -10.0 * torch.log10(dolp_mse.clamp_min(1e-12))
    return {
        "aolp_deg": error_deg.mean(),
        "aolp_masked_deg": _masked_mean(error_deg, mask),
        "mask_fraction": mask.float().mean(),
        "dolp_mae": F.l1_loss(pred_dolp, target_dolp),
        "dolp_psnr": psnr,
    }
