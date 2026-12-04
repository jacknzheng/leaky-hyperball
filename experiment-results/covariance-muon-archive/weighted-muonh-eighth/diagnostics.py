"""Read-only geometry measurements, shared by CPU tests and the GPU trainer."""
import torch

NORM_FIELDS = (
    'weight_pre', 'weight_post', 'actual_update_norm', 'actual_relative_update',
    'actual_radial_signed', 'actual_tangent_norm', 'actual_relative_tangent',
    'actual_tangent_fraction', 'actual_angle_radians',
    'optimizer_update_norm', 'optimizer_relative_update',
    'optimizer_radial_signed', 'optimizer_tangent_norm',
    'optimizer_relative_tangent', 'optimizer_tangent_fraction',
    'optimizer_angle_radians', 'raw_gradient_norm',
)


def update_geometry(before, after, optimizer_delta, gradient_norm):
    """Return one device vector; caller batches host transfers across matrices."""
    r = before.norm()
    values = [r, after.norm()]
    for delta in (after - before, optimizer_delta):
        length = delta.norm()
        radial = (before * delta).sum() / r
        tangent = (delta - (radial / r) * before).norm()
        values.extend((length, length / r, radial, tangent, tangent / r,
                       torch.where(length > 0, tangent / length, length.new_zeros(())),
                       torch.atan2(tangent, r + radial)))
    values.append(gradient_norm)
    return torch.stack(values)


def feature_geometry(before, after, relative_floor, absolute_floor):
    """Tokenwise angles and changes. Undefined angles are counted, never filled."""
    old_norm = before.norm(dim=-1)
    new_norm = after.norm(dim=-1)
    old_energy = old_norm.square()
    floor = (relative_floor * old_energy.mean()).clamp_min(absolute_floor)
    delta = after - before
    delta_energy = delta.square().sum(-1)
    valid = (old_norm > 0) & (new_norm > 0)
    unit_old = before / torch.where(old_norm > 0, old_norm, torch.ones_like(old_norm)).unsqueeze(-1)
    along = (after * unit_old).sum(-1)
    tangent = (after - along.unsqueeze(-1) * unit_old).norm(dim=-1)
    angles = torch.atan2(tangent, along)[valid]
    # Keep undefined values out of JSON: counts explain missing statistics.
    return dict(
        relative_rms=(delta_energy / old_energy.clamp_min(floor)).mean().sqrt().item(),
        absolute_rms=delta_energy.mean().sqrt().item(),
        angle_mean_radians=angles.mean().item() if angles.numel() else None,
        angle_rms_radians=angles.square().mean().sqrt().item() if angles.numel() else None,
        angle_sum_squares=angles.square().sum().item(), valid_angles=angles.numel(),
        angle_max_radians=angles.max().item() if angles.numel() else None,
        undefined_angles=int((~valid).sum()), token_count=before.shape[0],
        floor=floor.item(), floored_fraction=(old_energy < floor).float().mean().item(),
    )
