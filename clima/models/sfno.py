from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn

from .afno import AFNONet


@dataclass(frozen=True)
class SFNOConfig:
    dim: int = 256
    depth: int = 8
    num_blocks: int = 8
    patch: int = 2
    mlp_ratio: float = 4.0
    dropout: float = 0.0
    drop_path: float = 0.0
    lmax: int = 0
    noise_channels: int = 0
    noise_length_scale: float = 6.0

    def to_dict(self) -> dict:
        return {"arch": "sfno", **asdict(self)}


def legendre(lmax: int, mmax: int, x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    s = np.sqrt(np.clip(1.0 - x**2, 0.0, None))
    p = np.zeros((mmax, lmax, len(x)))
    pmm = np.full_like(x, np.sqrt(0.5))
    for m in range(mmax):
        if m > 0:
            pmm = np.sqrt((2 * m + 1) / (2 * m)) * s * pmm
        if m >= lmax:
            break
        p[m, m] = pmm
        if m + 1 < lmax:
            p[m, m + 1] = np.sqrt(2 * m + 3) * x * pmm
        for k in range(m + 2, lmax):
            a = np.sqrt((4 * k * k - 1) / (k * k - m * m))
            b = np.sqrt(((k - 1) ** 2 - m * m) / (4 * (k - 1) ** 2 - 1))
            p[m, k] = a * (x * p[m, k - 1] - b * p[m, k - 2])
    return p


def sht_matrices(lat: np.ndarray, lmax: int, mmax: int) -> tuple[np.ndarray, np.ndarray]:
    lat = np.asarray(lat, dtype=np.float64)
    if lmax > len(lat):
        raise ValueError(f"lmax={lmax} no puede pasar la cantidad de latitudes ({len(lat)})")
    synthesis = legendre(lmax, mmax, np.sin(np.deg2rad(lat)))
    root = np.sqrt(np.cos(np.deg2rad(lat)))
    analysis = np.zeros_like(synthesis)
    for m in range(min(mmax, lmax)):
        basis = synthesis[m, m:].T
        analysis[m, m:] = np.linalg.pinv(root[:, None] * basis) * root[None, :]
    return synthesis, analysis


def band_limits(n_lat: int, n_lon: int, lmax: int = 0) -> tuple[int, int]:
    lmax = lmax or n_lat
    return lmax, min(lmax, n_lon // 2)


class SphericalFilter(nn.Module):
    def __init__(self, dim: int, num_blocks: int, lat: np.ndarray, width: int, lmax: int = 0) -> None:
        super().__init__()
        if dim % num_blocks:
            raise ValueError("dim must be divisible by num_blocks")
        self.dim = dim
        self.num_blocks = num_blocks
        self.block = dim // num_blocks
        self.width = width
        self.lmax, self.mmax = band_limits(len(lat), width, lmax)
        synthesis, analysis = sht_matrices(lat, self.lmax, self.mmax)
        self.register_buffer("synthesis", torch.from_numpy(synthesis).float(), persistent=False)
        self.register_buffer("analysis", torch.from_numpy(analysis).float(), persistent=False)
        self.gain = nn.Parameter(torch.stack([torch.ones(self.lmax, dim), torch.zeros(self.lmax, dim)]))
        self.weight = nn.Parameter(0.02 * torch.randn(2, num_blocks, self.block, self.block))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=x.device.type, enabled=False):
            return self._spectral(x)

    def to_spectrum(self, x: torch.Tensor) -> torch.Tensor:
        f = torch.fft.rfft(x, dim=2, norm="forward")[:, :, : self.mmax]
        return torch.einsum("mlh,bhmd->blmd", self.analysis.to(f.dtype), f)

    def to_grid(self, coef: torch.Tensor) -> torch.Tensor:
        B, _, _, D = coef.shape
        g = torch.einsum("mlh,blmd->bhmd", self.synthesis.to(coef.dtype), coef)
        full = torch.zeros(B, g.shape[1], self.width // 2 + 1, D, dtype=g.dtype, device=g.device)
        full[:, :, : self.mmax] = g
        return torch.fft.irfft(full, n=self.width, dim=2, norm="forward")

    def _spectral(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        dtype = x.dtype
        coef = self.to_spectrum(x.float())
        B, L, M, D = coef.shape
        gain = torch.complex(self.gain[0].float(), self.gain[1].float())
        weight = torch.complex(self.weight[0].float(), self.weight[1].float())
        z = (coef * gain[None, :, None, :]).reshape(B, L, M, self.num_blocks, self.block)
        z = torch.einsum("...bi,bio->...bo", z, weight).reshape(B, L, M, D)
        return self.to_grid(z).to(dtype) + residual


def token_latitudes(lat: np.ndarray, patch: int) -> np.ndarray:
    lat = np.asarray(lat, dtype=np.float64)
    return lat.reshape(-1, patch).mean(axis=1)


def sfno_net(in_channels: int, out_channels: int, height: int, width: int, cfg: SFNOConfig, lat: np.ndarray) -> AFNONet:
    if len(lat) != height:
        raise ValueError("hace falta una latitud por fila de la grilla")
    if height % cfg.patch or width % cfg.patch:
        raise ValueError("grid must be divisible by patch")
    rows = token_latitudes(lat, cfg.patch)
    columns = width // cfg.patch
    return AFNONet(in_channels, out_channels, height, width, cfg, mixer=lambda: SphericalFilter(cfg.dim, cfg.num_blocks, rows, columns, cfg.lmax))
