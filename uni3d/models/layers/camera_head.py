import torch
import torch.nn as nn


class CameraHead2(nn.Module):
    def __init__(self, input_dim=1024):
        super().__init__()
        output_dim = input_dim

        self.more_mlps = nn.Sequential(
            nn.Linear(output_dim, output_dim),
            nn.ReLU(),
            nn.Linear(output_dim, output_dim),
            nn.ReLU(),
        )
        self.fc_t = nn.Linear(output_dim, 3)
        self.fc_rot = nn.Linear(output_dim, 9)

    def forward(self, feat):
        B, N, c = feat.shape
        feat = feat.reshape(B * N, c)  # [B*N, D]

        feat = self.more_mlps(feat)  # [B*N, D_]
        with torch.amp.autocast(device_type="cuda", enabled=False):
            out_t = self.fc_t(feat.float())  # [B*N,3]
            out_r = self.fc_rot(feat.float())  # [B*N,9]
            pose = self.convert_pose_to_4x4(B * N, out_r, out_t, feat.device)

        return pose

    def convert_pose_to_4x4(self, B, out_r, out_t, device):
        out_r = self.svd_orthogonalize(out_r)  # [N,3,3]
        pose = torch.zeros((B, 4, 4), device=device)
        pose[:, :3, :3] = out_r
        pose[:, :3, 3] = out_t
        pose[:, 3, 3] = 1.0
        return pose

    def svd_orthogonalize(self, m):
        """Convert 9D representation to SO(3) using SVD orthogonalization.

        Args:
          m: [BATCH, 3, 3] 3x3 matrices.

        Returns:
          [BATCH, 3, 3] SO(3) rotation matrices.
        """
        if m.dim() < 3:
            m = m.reshape((-1, 3, 3))
        m_transpose = torch.transpose(
            torch.nn.functional.normalize(m, p=2, dim=-1), dim0=-1, dim1=-2
        )
        u, s, v = torch.svd(m_transpose)
        det = torch.det(torch.matmul(v, u.transpose(-2, -1)))
        # Check orientation reflection.
        r = torch.matmul(
            torch.cat([v[:, :, :-1], v[:, :, -1:] * det.view(-1, 1, 1)], dim=2),
            u.transpose(-2, -1),
        )
        return r
