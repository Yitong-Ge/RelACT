"""RelAct policy: CVAE action chunking (ACT backbone) with
  * the auxiliary perception head          (Sec. III-B, Eq. aux_head / aux_loss)
  * the coupling-adaptive RPR              (Sec. III-C, Eq. rel_branch / blend)
  * the deformation-aware BAF              (Sec. III-D, Eq. baf_fused / baf_gate)
  * the trajectory smoothness regularizer  (Sec. III-E, Eq. smooth_loss)

Ablation switches (all set through ``RelActConfig``):
  rpr: 'none'      absolute regression as in ACT
       'always'    always-relative RPR (c_k = 1)
       'adaptive'  coupling-adaptive RPR (paper)
  baf: 'none' | 'fixed'    g_k = sigma(gamma_k)
       'coupling'          g_k = sg(c_k) sigma(gamma_k)
       'deform'            g_k = sg(c_k) sigma(gamma_k + w_g^T sg(|eta_k|))   (paper)
  use_aux: auxiliary head on/off (required by rpr='adaptive' and baf in {'coupling','deform'})
  lambda_smooth: TSR weight (0 disables TSR)
"""
import math
from argparse import Namespace
from dataclasses import dataclass, asdict

import torch
from torch import nn
from torch.nn import functional as F
import torchvision.transforms as transforms

from . import quat as Q
from .actions import N_A, N_ARM, N_STATE, LEFT_IDX, RIGHT_IDX, PL, QL, PR, QR, GL, GR

N_ETA = 5


@dataclass
class RelActConfig:
    # backbone (ACT defaults used in the paper, Section S.VIII)
    hidden_dim: int = 512
    dim_feedforward: int = 3200
    enc_layers: int = 4
    dec_layers: int = 7
    nheads: int = 8
    dropout: float = 0.1
    latent_dim: int = 32
    chunk_size: int = 50
    state_dim: int = N_STATE        # end-effector poses (14) + hand joints (12)
    camera_names: tuple = ("head",)
    backbone: str = "resnet18"
    pretrained_backbone: bool = True
    lr: float = 1e-5
    lr_backbone: float = 1e-5
    weight_decay: float = 1e-4
    # RelAct components
    rpr: str = "adaptive"
    baf: str = "deform"
    use_aux: bool = True
    baf_inner_dim: int = 16
    baf_heads: int = 2
    # loss weights (Section S.VIII)
    lambda_kl: float = 10.0
    lambda_smooth: float = 0.002
    lambda_aux: float = 0.1
    lambda_c: float = 1.0
    huber_zeta: float = 1.0

    def validate(self):
        assert self.rpr in ("none", "always", "adaptive"), self.rpr
        assert self.baf in ("none", "fixed", "coupling", "deform"), self.baf
        if self.rpr == "adaptive" or self.baf in ("coupling", "deform"):
            assert self.use_aux, "rpr='adaptive' and coupling/deform gates need the auxiliary head"
        return self

    def to_dict(self):
        d = asdict(self)
        d["camera_names"] = list(self.camera_names)
        return d


# --------------------------------------------------------------------------
# ACT backbone parts
# --------------------------------------------------------------------------
def _build_detr_parts(cfg):
    from detr.models import backbone as _bb
    from detr.models.backbone import build_backbone
    from detr.models.transformer import build_transformer, TransformerEncoder, TransformerEncoderLayer

    if not cfg.pretrained_backbone:                           # offline tests
        _bb.is_main_process = lambda: False
    args = Namespace(
        hidden_dim=cfg.hidden_dim, dropout=cfg.dropout, nheads=cfg.nheads,
        dim_feedforward=cfg.dim_feedforward, enc_layers=cfg.enc_layers,
        dec_layers=cfg.dec_layers, pre_norm=False, backbone=cfg.backbone,
        lr_backbone=cfg.lr_backbone, masks=False, dilation=False,
        position_embedding="sine", use_gated_cross_attn=False,
    )
    backbone = build_backbone(args)
    transformer = build_transformer(args)
    enc_layer = TransformerEncoderLayer(cfg.hidden_dim, cfg.nheads, cfg.dim_feedforward,
                                        cfg.dropout, "relu", False)
    encoder = TransformerEncoder(enc_layer, cfg.enc_layers, None)
    return backbone, transformer, encoder


def _sinusoid_table(n_position, d_hid):
    pos = torch.arange(n_position, dtype=torch.float64).unsqueeze(1)
    idx = torch.arange(d_hid, dtype=torch.float64).unsqueeze(0)
    angle = pos / torch.pow(10000.0, 2 * torch.div(idx, 2, rounding_mode="floor") / d_hid)
    table = torch.zeros(n_position, d_hid, dtype=torch.float64)
    table[:, 0::2] = torch.sin(angle[:, 0::2])
    table[:, 1::2] = torch.cos(angle[:, 1::2])
    return table.float().unsqueeze(0)


def reparametrize(mu, logvar):
    return mu + (0.5 * logvar).exp() * torch.randn_like(mu)


def kl_divergence(mu, logvar):
    klds = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
    return klds.sum(1).mean(0)


# --------------------------------------------------------------------------
# BAF
# --------------------------------------------------------------------------
class BimanualActionFusion(nn.Module):
    """Deformation-aware BAF (Algorithm S2). Operates on the standardized
    head output of the relative branch (or of the absolute action when
    rpr='none')."""

    def __init__(self, chunk_size, mode, inner_dim=16, num_heads=2):
        super().__init__()
        self.mode = mode
        self.left_proj = nn.Linear(N_ARM, inner_dim)
        self.right_proj = nn.Linear(N_ARM, inner_dim)
        self.cross_attn = nn.MultiheadAttention(inner_dim, num_heads, batch_first=True)
        self.out_proj = nn.Linear(inner_dim, N_ARM)
        self.gamma = nn.Parameter(torch.zeros(chunk_size))          # gamma = 0
        if mode == "deform":
            self.w_g = nn.Parameter(torch.zeros(N_ETA))               # w_g = 0
        self.register_buffer("left_idx", torch.tensor(LEFT_IDX), persistent=False)
        self.register_buffer("right_idx", torch.tensor(RIGHT_IDX), persistent=False)

    def gate(self, c=None, eta_abs=None):
        """g_k of Eq. (baf_gate); returns (B, H, 1). c, eta_abs already detached."""
        logits = self.gamma.view(1, -1, 1)
        if self.mode == "deform":
            logits = logits + (eta_abs * self.w_g).sum(-1, keepdim=True)
        g = torch.sigmoid(logits)
        if self.mode in ("coupling", "deform"):
            g = c.unsqueeze(-1) * g
        return g

    def forward(self, a, c=None, eta_abs=None):
        left = a.index_select(-1, self.left_idx)
        right = a.index_select(-1, self.right_idx)
        lh, rh = self.left_proj(left), self.right_proj(right)
        attn, _ = self.cross_attn(lh, rh, rh)
        d = self.out_proj(attn)
        g = self.gate(c, eta_abs)
        if g.shape[0] != a.shape[0]:
            g = g.expand(a.shape[0], -1, -1)
        left_fused = left + g * d
        out = a.clone()
        out[..., self.left_idx] = left_fused
        return out, g.squeeze(-1)


# --------------------------------------------------------------------------
# Policy
# --------------------------------------------------------------------------
class RelActPolicy(nn.Module):
    def __init__(self, cfg: RelActConfig, stats: dict):
        super().__init__()
        self.cfg = cfg.validate()
        H, d = cfg.chunk_size, cfg.hidden_dim
        self.H = H

        backbone, transformer, encoder = _build_detr_parts(cfg)
        self.backbone = backbone
        self.transformer = transformer
        self.encoder = encoder
        self.input_proj = nn.Conv2d(backbone.num_channels, d, kernel_size=1)
        self.input_proj_robot_state = nn.Linear(cfg.state_dim, d)
        self.query_embed = nn.Embedding(H, d)
        # CVAE encoder
        self.cls_embed = nn.Embedding(1, d)
        self.encoder_action_proj = nn.Linear(N_A, d)
        self.encoder_joint_proj = nn.Linear(cfg.state_dim, d)
        self.latent_proj = nn.Linear(d, cfg.latent_dim * 2)
        self.register_buffer("pos_table", _sinusoid_table(1 + 1 + H, d))
        self.latent_out_proj = nn.Linear(cfg.latent_dim, d)
        self.additional_pos_embed = nn.Embedding(2, d)

        # heads
        self.action_head = nn.Linear(d, N_A)            # relative action (or absolute if rpr='none')
        if cfg.rpr == "adaptive":
            self.abs_left_head = nn.Linear(d, 7)        # absolute left-arm branch
        if cfg.use_aux:
            self.aux_head = nn.Linear(d, N_ETA + 1)     # eta (normalized) and coupling logit
        if cfg.baf != "none":
            self.baf = BimanualActionFusion(H, cfg.baf, cfg.baf_inner_dim, cfg.baf_heads)

        # normalization statistics (Section S.VI)
        for k in ("qpos_mean", "qpos_std", "act_mean", "act_std",
                  "abs_mean", "abs_std", "absL_mean", "absL_std", "eta_scale"):
            v = stats.get(k)
            if v is None:
                v = torch.zeros(N_ETA) if k == "eta_scale" else None
            if v is not None:
                self.register_buffer(k, torch.as_tensor(v, dtype=torch.float32))
        self.img_norm = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                             std=[0.229, 0.224, 0.225])

    # ------------------------------------------------------------------
    def _features(self, qpos_n, image, target_n=None, is_pad=None):
        """Decoder features F_k (B, H, d) and the CVAE posterior."""
        bs = qpos_n.shape[0]
        d = self.cfg.hidden_dim
        if target_n is not None:
            a_emb = self.encoder_action_proj(target_n)
            q_emb = self.encoder_joint_proj(qpos_n).unsqueeze(1)
            cls = self.cls_embed.weight.unsqueeze(0).repeat(bs, 1, 1)
            x = torch.cat([cls, q_emb, a_emb], dim=1).permute(1, 0, 2)
            pad = torch.cat([torch.zeros(bs, 2, dtype=torch.bool, device=qpos_n.device), is_pad], dim=1)
            pos = self.pos_table.clone().detach().permute(1, 0, 2)
            enc = self.encoder(x, pos=pos, src_key_padding_mask=pad)[0]
            lat = self.latent_proj(enc)
            mu, logvar = lat[:, :self.cfg.latent_dim], lat[:, self.cfg.latent_dim:]
            z = reparametrize(mu, logvar)
        else:
            mu = logvar = None
            z = torch.zeros(bs, self.cfg.latent_dim, device=qpos_n.device)
        latent_input = self.latent_out_proj(z)

        image = self.img_norm(image)
        feats, poss = [], []
        for cam in range(image.shape[1]):
            f, p = self.backbone(image[:, cam])
            feats.append(self.input_proj(f[0]))
            poss.append(p[0])
        src = torch.cat(feats, dim=3)
        pos = torch.cat(poss, dim=3)
        proprio = self.input_proj_robot_state(qpos_n)
        hs = self.transformer(src, None, self.query_embed.weight, pos,
                              latent_input, proprio, self.additional_pos_embed.weight)[-1]   # last decoder layer
        return hs, mu, logvar

    # ------------------------------------------------------------------
    def _denorm(self, x, mean, std):
        return x * std + mean

    def _reconstruct(self, fused_n, absL_n, c):
        """Executable absolute chunk Y (physical units, wxyz), Eq. rel_branch/blend."""
        cfg = self.cfg
        if cfg.rpr == "none":
            y = self._denorm(fused_n, self.act_mean, self.act_std)
            return torch.cat([y[..., PL], Q.normalize(y[..., QL]), y[..., PR],
                              Q.normalize(y[..., QR]), y[..., GL], y[..., GR]], dim=-1)
        r = self._denorm(fused_n, self.act_mean, self.act_std)
        q_r = Q.normalize(r[..., QR])
        dq = Q.normalize(r[..., QL])
        p_rel = Q.rotate(q_r, r[..., PL]) + r[..., PR]
        q_rel = Q.normalize(Q.mul(q_r, dq))
        if cfg.rpr == "always":
            p_l, q_l = p_rel, q_rel
        else:
            a_abs = self._denorm(absL_n, self.absL_mean, self.absL_std)
            p_abs, q_abs = a_abs[..., 0:3], Q.normalize(a_abs[..., 3:7])
            cc = c.unsqueeze(-1)
            p_l = cc * p_rel + (1.0 - cc) * p_abs
            q_l = Q.slerp(q_abs, q_rel, cc)
        return torch.cat([p_l, q_l, r[..., PR], q_r, r[..., GL], r[..., GR]], dim=-1)

    def _smooth_loss(self, y, is_pad):
        """TSR, Eq. (smooth_loss), with chunk-wise quaternion alignment."""
        y = torch.cat([y[..., PL], Q.align_sequence(y[..., QL]), y[..., PR],
                       Q.align_sequence(y[..., QR]), y[..., 14:]], dim=-1)
        d2 = (y[:, 2:] - 2.0 * y[:, 1:-1] + y[:, :-2]) / self.abs_std        # Lambda
        valid = ~(is_pad[:, 2:] | is_pad[:, 1:-1] | is_pad[:, :-2])           # drop padded steps
        sq = d2.pow(2).sum(-1) * valid
        return sq.sum() / (valid.sum().clamp_min(1) * N_A)

    # ------------------------------------------------------------------
    def forward_chunk(self, qpos_n, image, c_now, target_n=None, is_pad=None):
        """Shared forward pass. Returns a dict with all intermediate outputs."""
        cfg = self.cfg
        hs, mu, logvar = self._features(qpos_n, image, target_n, is_pad)
        out = dict(mu=mu, logvar=logvar)
        a_n = self.action_head(hs)
        out["action_n"] = a_n

        c_used = None
        eta_hat = None
        if cfg.use_aux:
            aux = self.aux_head(hs)
            eta_hat, c_logit = aux[..., :N_ETA], aux[..., N_ETA]
            c_hat = torch.sigmoid(c_logit)
            out.update(eta_hat=eta_hat, c_logit=c_logit, c_hat=c_hat)
            # current step: measured indicator; future steps: prediction (sg)
            c_used = torch.cat([c_now.view(-1, 1).to(c_hat.dtype), c_hat[:, 1:]], dim=1).detach()
            out["c_used"] = c_used

        if cfg.baf != "none":
            eta_abs = eta_hat.abs().detach() if eta_hat is not None else None
            fused_n, g = self.baf(a_n, c_used, eta_abs)
            out["gate"] = g
        else:
            fused_n = a_n
        out["fused_n"] = fused_n

        absL_n = self.abs_left_head(hs) if cfg.rpr == "adaptive" else None
        out["absL_n"] = absL_n
        out["Y"] = self._reconstruct(fused_n, absL_n, c_used)
        return out

    def compute_loss(self, batch):
        """batch: dict from RelActDataset (already on device)."""
        cfg = self.cfg
        out = self.forward_chunk(batch["qpos"], batch["image"], batch["c_now"],
                                 batch["target"], batch["is_pad"])
        m = (~batch["is_pad"]).float()                                   # m_k
        msum = m.sum().clamp_min(1.0)
        losses = {}
        rec = (out["fused_n"] - batch["target"]).abs().mean(-1)          # (1/n_a)||.||_1
        if cfg.rpr == "adaptive":
            rec = rec + (out["absL_n"] - batch["target_absL"]).abs().mean(-1)   # (1/7)||.||_1
        losses["recon"] = (rec * m).sum() / msum
        losses["kl"] = kl_divergence(out["mu"], out["logvar"])
        total = losses["recon"] + cfg.lambda_kl * losses["kl"]

        if cfg.lambda_smooth > 0:
            losses["smooth"] = self._smooth_loss(out["Y"], batch["is_pad"])
            total = total + cfg.lambda_smooth * losses["smooth"]

        if cfg.use_aux:
            w = m * batch["chi"]                                          # m_k chi_k
            w_c = m * batch.get("chi_c", batch["chi"])                     # = w for full labels
            hub = F.huber_loss(out["eta_hat"], batch["eta"], reduction="none",
                               delta=cfg.huber_zeta).sum(-1)
            bce = F.binary_cross_entropy_with_logits(out["c_logit"], batch["c"], reduction="none")
            losses["aux_eta"] = (hub * w).sum() / w.sum().clamp_min(1.0)
            losses["aux_c"] = (bce * w_c).sum() / w_c.sum().clamp_min(1.0)
            # with chi_c = chi this equals sum_k m chi (Huber + lambda_c BCE) / sum_k m chi
            losses["aux"] = losses["aux_eta"] + cfg.lambda_c * losses["aux_c"]
            total = total + cfg.lambda_aux * losses["aux"]
        losses["loss"] = total
        return losses, out

    @torch.no_grad()
    def act(self, qpos_n, image, c_now):
        """Deployment: z = 0, returns the executable chunk Y (B, H, 26) in
        physical units with wxyz quaternions, and diagnostics."""
        out = self.forward_chunk(qpos_n, image, c_now)
        return out["Y"], out

    # ------------------------------------------------------------------
    def configure_optimizer(self):
        bb = [p for n, p in self.named_parameters() if n.startswith("backbone") and p.requires_grad]
        rest = [p for n, p in self.named_parameters() if not n.startswith("backbone") and p.requires_grad]
        return torch.optim.AdamW([{"params": rest},
                                  {"params": bb, "lr": self.cfg.lr_backbone}],
                                 lr=self.cfg.lr, weight_decay=self.cfg.weight_decay)

    def added_parameter_count(self):
        n = 0
        for name in ("baf", "abs_left_head", "aux_head"):
            if hasattr(self, name):
                n += sum(p.numel() for p in getattr(self, name).parameters())
        return n
