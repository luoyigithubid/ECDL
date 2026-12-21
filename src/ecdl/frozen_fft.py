"""Common Fourier-domain ADMM for frozen convolutional L1 coding."""

import time

import numpy as np
import torch

from .baselines import FrozenDictionary, as_nchw


class FourierFrozenDictionary(FrozenDictionary):
    """Use the same fixed-rho solver for CDL, atom expansion, and regular ECDL."""

    def __init__(self, model, lmbda, options, *, device, rho, relative_gap):
        super().__init__(model, lmbda, options)
        if self.method == "DL" or any(field["representation"] == "irrep"
                                      for field in self.config.get("code_fields", [])):
            raise ValueError("Fourier frozen coding requires convolutional entrywise L1 codes.")
        if not (np.isfinite(rho) and rho > 0 and 0 < relative_gap < 1 and self.lmbda > 0):
            raise ValueError("Fourier coding requires positive lambda, rho and relative gap in (0, 1).")
        self.device = torch.device(device)
        self.rho = rho
        self.target = relative_gap
        self.shape = None

    @staticmethod
    def _spectrum(value, shape=None):
        return torch.fft.rfft2(value, s=shape).permute(2, 3, 1, 0).contiguous()

    def _spatial(self, spectrum):
        return torch.fft.irfft2(spectrum.permute(3, 2, 0, 1).contiguous(), s=self.shape)

    def _prepare(self, shape):
        if self.shape == shape:
            return
        self.shape = shape
        # Input shape for _spectrum places the output components on matrix rows.
        kernels = torch.as_tensor(self.D.transpose(3, 2, 0, 1).copy(), device=self.device)
        self.synthesis = self._spectrum(kernels, shape)
        if self.method == "ECDL":
            self.synthesis = self.synthesis.conj().resolve_conj()
        self.adjoint = self.synthesis.mH.contiguous()
        gram = self.synthesis @ self.adjoint
        identity = torch.eye(gram.shape[-1], dtype=gram.dtype, device=self.device)
        self.gain = torch.linalg.solve(gram + self.rho * identity, self.synthesis).mH.contiguous()

    def _relative_gaps(self, source, code):
        residual = source - self._spatial(self.synthesis @ self._spectrum(code))
        dot = (source * residual).flatten(1).sum(1, dtype=torch.float64)
        norm_sq = residual.square().flatten(1).sum(1, dtype=torch.float64)
        l1 = code.abs().flatten(1).sum(1, dtype=torch.float64)
        peak = self._spatial(self.adjoint @ self._spectrum(residual)).flatten(1).abs().amax(1)
        # Scale the residual to satisfy the dual constraint ||D* u||_inf <= lambda.
        scale = torch.minimum(
            (dot / norm_sq.clamp_min(1e-30)).clamp_min(0),
            self.lmbda / (peak.to(torch.float64) * (1 + 2e-6)).clamp_min(1e-30),
        )
        primal = 0.5 * norm_sq + self.lmbda * l1
        dual = scale * dot - 0.5 * scale.square() * norm_sq
        return ((primal - dual) / primal.clamp_min(1e-30)).clamp_min(0)

    @torch.no_grad()
    def encode(self, signals):
        start = time.perf_counter()
        signals = as_nchw(signals).astype(self.D.dtype, copy=False)
        if signals.shape[1] != self.D.shape[2] or min(signals.shape[-2:]) < self.D.shape[0]:
            raise ValueError("Input channels or spatial dimensions are incompatible with D.")
        self._prepare(signals.shape[-2:])
        source = torch.as_tensor(np.ascontiguousarray(signals), device=self.device)
        target = self._spectrum(source)
        code = source.new_zeros((len(source), self.D.shape[-1], *self.shape))
        dual = torch.zeros_like(code)
        limit = self.options["MaxMainIter"]
        if limit < 1:
            raise ValueError("MaxMainIter must be positive.")
        threshold = self.lmbda / self.rho
        for step in range(1, limit + 1):
            shifted = self._spectrum(code - dual)
            update = shifted + self.gain @ (target - self.synthesis @ shifted)
            relaxed = 1.6 * self._spatial(update) - 0.6 * code + dual
            dual = relaxed.clamp(-threshold, threshold)
            code = relaxed - dual
            if step % 50 == 0 or step == limit:
                gap = float(self._relative_gaps(source, code).max().item())
                if not np.isfinite(gap):
                    raise FloatingPointError("Nonfinite frozen-coding duality gap.")
                if gap <= self.target:
                    break
        self.last_stats = {
            "iterations": step, "seconds": time.perf_counter() - start,
            "relative_duality_gap": gap, "gap_target_met": gap <= self.target,
            "hit_iteration_limit": step == limit and gap > self.target,
        }
        return np.roll(code.cpu().numpy(), (self.code_phase,) * 2, axis=(-2, -1))
