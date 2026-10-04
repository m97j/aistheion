"""Action-conditioned latent objectives and explicit target-encoder ownership.

SIGReg follows the single-device statistic in lucas-maes/le-wm/module.py.
The surrounding causal architecture is a research adaptation, not a LeWM replica.
"""
import math
import torch
from torch import nn


class RunningStandardizer(nn.Module):
    """Center and scale each latent dimension with running or per-batch statistics.

    ``mode="running"``: every observation's output depends only on that
    observation and on buffered statistics, so no batch example enters another
    example's output or gradient. In training mode the buffers are refreshed
    *after* the output is computed, from detached statistics of the valid
    observations, with the given momentum. The first training batch initializes
    the buffers from its own statistics and is standardized by them (a disclosed
    data-dependent initialization). In evaluation mode the buffers are read only.
    This is the temporal-centering class of intervention, not BatchNorm.

    ``mode="batch"``: in training mode the output is standardized by the mean and
    variance of the current batch's valid observations, with gradients flowing
    through those statistics as in BatchNorm without affine parameters; the
    buffers are then refreshed from the detached statistics (first batch
    initializes them) and serve evaluation. Training outputs therefore couple
    the examples of a batch, which is acceptable only where the output feeds
    batch-level objectives rather than the causal belief path.
    """
    def __init__(self, dim, *, momentum=.1, epsilon=1e-8, mode="running"):
        super().__init__()
        if type(dim) is not int or dim <= 0:
            raise ValueError("standardizer dimension must be a positive integer")
        if type(momentum) not in (int, float) or not math.isfinite(momentum) or not 0 < momentum <= 1:
            raise ValueError("standardization momentum must be in (0, 1]")
        if type(epsilon) not in (int, float) or not math.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("standardization epsilon must be finite and positive")
        if mode not in {"running", "batch"}:
            raise ValueError("standardizer mode must be running/batch")
        self.momentum, self.epsilon, self.mode = float(momentum), float(epsilon), mode
        self.register_buffer("running_mean", torch.zeros(dim))
        self.register_buffer("running_var", torch.ones(dim))
        self.register_buffer("initialized", torch.zeros((), dtype=torch.int64))
        self.register_buffer("updates", torch.zeros((), dtype=torch.int64))

    @staticmethod
    def _select(values, valid):
        if valid is not None:
            if valid.dtype != torch.bool or valid.shape != values.shape[:-1]:
                raise ValueError("valid mask must be boolean with the observation geometry")
            return values[valid]
        return values.reshape(-1, values.shape[-1])

    def _statistics(self, x, valid):
        with torch.no_grad(), torch.autocast(device_type=x.device.type, enabled=False):
            values = self._select(x.detach().float(), valid)
            if values.shape[0] < 2:
                return None
            return values.mean(0), values.var(0, unbiased=False)

    def _refresh(self, pending):
        with torch.no_grad():
            if int(self.initialized) == 0:
                self.running_mean.copy_(pending[0])
                self.running_var.copy_(pending[1])
                self.initialized.fill_(1)
            else:
                self.running_mean.lerp_(pending[0], self.momentum)
                self.running_var.lerp_(pending[1], self.momentum)
            self.updates.add_(1)

    def forward(self, x, valid=None):
        if x.ndim < 2 or x.shape[-1] != self.running_mean.shape[0]:
            raise ValueError("standardizer input must end with the latent dimension")
        if self.mode == "batch" and self.training:
            with torch.autocast(device_type=x.device.type, enabled=False):
                values = self._select(x.float(), valid)
                if values.shape[0] < 2:
                    raise ValueError("batch standardization needs at least two valid observations")
                mean, var = values.mean(0), values.var(0, unbiased=False)
                output = (x.float() - mean) / torch.sqrt(var + self.epsilon)
            self._refresh((mean.detach(), var.detach()))
            return output.to(x.dtype)
        pending = None
        if self.training:
            pending = self._statistics(x, valid)
            if pending is not None and int(self.initialized) == 0:
                self._refresh(pending)
                pending = None
        with torch.autocast(device_type=x.device.type, enabled=False):
            output = (x.float() - self.running_mean) / torch.sqrt(self.running_var + self.epsilon)
        if pending is not None:
            self._refresh(pending)
        return output.to(x.dtype)


class LatentProjector(nn.Module):
    """Per-observation projector: no batch/time normalization information leak.

    ``standardization="running"`` keeps the output centered and scaled with
    buffered statistics (see RunningStandardizer). ``standardization="batch"``
    standardizes the training output by the current batch's statistics, with
    gradients through them and no affine parameters, and uses the buffered
    statistics in evaluation; it couples the examples of a batch and is meant
    for the target and regularizer path only. ``standardization="initial"``
    performs a one-time data-dependent initialization: on the first training
    batch the per-dimension mean and standard deviation of the output are folded
    into the last linear layer's weight and bias, after which the projector is a
    plain per-frame network with no runtime statistics, no division and no
    cross-example coupling. The default is the plain per-frame projector.
    """
    def __init__(self, input_dim, hidden_dim, output_dim, *, standardization="none",
                 momentum=.1, epsilon=1e-8):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.LayerNorm(hidden_dim),
                                 nn.GELU(), nn.Linear(hidden_dim, output_dim))
        if standardization not in {"none", "running", "batch", "initial"}:
            raise ValueError("standardization must be none/running/batch/initial")
        if type(epsilon) not in (int, float) or not math.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("standardization epsilon must be finite and positive")
        self.standardization = standardization
        self.epsilon = float(epsilon)
        self.standardizer = (RunningStandardizer(output_dim, momentum=momentum, epsilon=epsilon,
                                                 mode=standardization)
                             if standardization in {"running", "batch"} else None)
        if standardization == "initial":
            self.register_buffer("initial_standardized", torch.zeros((), dtype=torch.int64))

    @torch.no_grad()
    def _fold_initial_statistics(self, x, valid):
        """Fold first-batch output statistics into the last linear layer, once."""
        with torch.autocast(device_type=x.device.type, enabled=False):
            y = self.net(x.detach().float())
            if valid is not None:
                if valid.dtype != torch.bool or valid.shape != y.shape[:-1]:
                    raise ValueError("valid mask must be boolean with the observation geometry")
                values = y[valid]
            else:
                values = y.reshape(-1, y.shape[-1])
            if values.shape[0] < 2:
                return
            mean = values.mean(0)
            std = (values.var(0, unbiased=False) + self.epsilon).sqrt()
            last = self.net[-1]
            last.weight.div_(std[:, None])
            last.bias.sub_(mean).div_(std)
            self.initial_standardized.fill_(1)

    def forward(self, x, valid=None):
        if self.standardization == "initial" and self.training and int(self.initial_standardized) == 0:
            self._fold_initial_statistics(x, valid)
        y = self.net(x)
        return y if self.standardizer is None else self.standardizer(y, valid)


def sigreg(embeddings, *, knots=17, projections=1024, directions=None):
    """Epps-Pulley statistic, separately across B for every time in [B,T,D].

    Integration, characteristic functions, and reductions run in FP32 even under
    autocast. Time is never substituted for independent batch samples. Random
    directions use the checkpointed device RNG. Accumulation is a mean of local
    microbatch statistics, not a statistic on the concatenated effective batch.
    """
    if embeddings.ndim != 3 or embeddings.shape[0] < 2 or min(embeddings.shape[1:]) < 1:
        raise ValueError("SIGReg requires [B,T,D] with B >= 2")
    if type(knots) is not int or knots < 2 or type(projections) is not int or projections < 1:
        raise ValueError("SIGReg requires integer knots >= 2 and projections >= 1")
    with torch.autocast(device_type=embeddings.device.type, enabled=False):
        x = embeddings.float().transpose(0, 1)
        if directions is None:
            directions = torch.randn(x.shape[-1], projections, device=x.device, dtype=torch.float32)
        elif directions.shape != (x.shape[-1], projections):
            raise ValueError("SIGReg directions have an incompatible shape")
        directions = directions.to(device=x.device, dtype=torch.float32)
        norms = directions.norm(dim=0)
        if not torch.isfinite(directions).all() or (norms == 0).any():
            raise ValueError("SIGReg directions must be finite and nonzero")
        directions = directions / norms
        frequencies = torch.linspace(0, 3, knots, device=x.device, dtype=torch.float32)
        gaussian = torch.exp(-frequencies.square() / 2)
        weights = torch.full_like(frequencies, 6 / (knots - 1))
        weights[0] = weights[-1] = 3 / (knots - 1)
        weights = weights * gaussian
        angles = (x @ directions).unsqueeze(-1) * frequencies
        error = (angles.cos().mean(dim=1) - gaussian).square() + angles.sin().mean(dim=1).square()
        return ((error @ weights) * x.shape[1]).mean()


def variance_floor(embeddings, *, target_std=1., epsilon=1e-4):
    """VICReg-style std hinge across B, independently for each [T,D] entry.

    Mean(relu(target_std - sqrt(sample_variance_B + epsilon))) follows the
    official VICReg std term: https://arxiv.org/abs/2105.04906v3 and
    https://github.com/facebookresearch/vicreg/blob/main/main_vicreg.py .
    This applies one term to the selected temporal embedding stream alongside
    SIGReg; it is not the full two-view VICReg objective or a covariance loss.

    Statistics only affect the loss; actor/transition forward activations are
    not batch-normalized or coupled to future inputs. Accumulation averages
    microbatch losses, not a larger-batch statistic. An exactly constant stream
    remains stationary (zero variance gradient), so this is no collapse-proof
    guarantee. Small nonzero deviations receive epsilon-regularized gradients.
    """
    if embeddings.ndim != 3 or embeddings.shape[0] < 2 or min(embeddings.shape[1:]) < 1:
        raise ValueError("variance floor requires [B,T,D] with B >= 2")
    for name, value in (("target_std", target_std), ("epsilon", epsilon)):
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"variance {name} must be finite and positive")
    if not embeddings.is_floating_point() or not torch.isfinite(embeddings).all():
        raise ValueError("variance embeddings must be finite floating-point values")
    with torch.autocast(device_type=embeddings.device.type, enabled=False):
        x = embeddings.float()
        std = (x.var(dim=0, unbiased=True) + epsilon).sqrt()
        return (target_std - std).relu().mean()


@torch.no_grad()
def representation_diagnostics(embeddings):
    """Collapse diagnostics over batch, reported separately from prediction loss."""
    with torch.autocast(device_type=embeddings.device.type, enabled=False):
        x = embeddings.detach().float()
        std = x.std(dim=0, unbiased=False)
        # A batch-centered covariance spectrum can never have rank above B-1.
        centered = x - x.mean(dim=0, keepdim=True)
        spectrum = torch.linalg.svdvals(centered.transpose(0, 1)).square()
        probability = spectrum / spectrum.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        rank = torch.exp(-(probability * probability.clamp_min(1e-12).log()).sum(dim=-1))
        rank = torch.where(spectrum.sum(dim=-1) > 1e-12, rank, torch.zeros_like(rank))
        return {"latent_std": std.mean(), "latent_low_std_fraction": (std < .1).float().mean(),
                "latent_effective_rank": rank.mean()}
