import torch
import torch.nn.functional as F
from .perceptual import PerceptualLoss


class NVSLoss(torch.nn.Module):
    """rendering / target: [B, n_target, 3, H, W] in [0, 1]."""

    def __init__(
        self,
        l2_weight=1.0,
        lpips_weight=0.5,
        perceptual_weight=0.5,
        perceptual_weights=None,
    ):
        super().__init__()
        self.l2_weight = l2_weight
        self.lpips_weight = lpips_weight
        self.perceptual_weight = perceptual_weight

        if lpips_weight > 0:
            import lpips as lpips_lib

            self.lpips_fn = lpips_lib.LPIPS(net="vgg").eval()
            for p in self.lpips_fn.parameters():
                p.requires_grad = False

        if perceptual_weight > 0:
            self.perceptual_fn = PerceptualLoss(perceptual_weights).eval()
            for p in self.perceptual_fn.parameters():
                p.requires_grad = False

    def forward(self, rendering, target):
        B, V, C, H, W = rendering.shape
        pred = rendering.reshape(B * V, C, H, W).float()
        gt = target.reshape(B * V, C, H, W).float()

        details = {}
        l2 = F.mse_loss(pred, gt)
        details["nvs_l2_loss"] = l2
        details["nvs_psnr"] = -10.0 * torch.log10(l2.clamp(min=1e-8))

        lpips_val = torch.tensor(0.0, device=pred.device)
        if self.lpips_weight > 0:
            lpips_val = self.lpips_fn(pred * 2 - 1, gt * 2 - 1).mean()
        details["nvs_lpips_loss"] = lpips_val

        perc_val = torch.tensor(0.0, device=pred.device)
        if self.perceptual_weight > 0:
            perc_val = self.perceptual_fn(pred, gt)
        details["nvs_perceptual_loss"] = perc_val

        total = (
            self.l2_weight * l2
            + self.lpips_weight * lpips_val
            + self.perceptual_weight * perc_val
        )
        details["nvs_loss"] = total
        return total, details
