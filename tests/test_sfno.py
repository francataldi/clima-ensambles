from pathlib import Path

import numpy as np
import pytest
import torch

from clima.data.dataset import N_DYNAMIC
from clima.data.synthetic import wb2_grid
from clima.ensemble import EnsembleConfig
from clima.evaluate import evaluate
from clima.models.afno import AFNOConfig
from clima.models.forecaster import Forecaster, load_forecaster, model_config, save_forecaster
from clima.models.sfno import SFNOConfig, SphericalFilter, legendre, sht_matrices, token_latitudes
from clima.train import TrainConfig, train

ROOT = Path(__file__).resolve().parents[1]
TINY = SFNOConfig(dim=16, depth=1, num_blocks=2, patch=2, dropout=0.1, noise_channels=2)
LAT = token_latitudes(wb2_grid()[0], 2)


def random_spectrum(f: SphericalFilter, dim: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    coef = torch.complex(torch.randn(1, f.lmax, f.mmax, dim, generator=g), torch.randn(1, f.lmax, f.mmax, dim, generator=g))
    degree = torch.arange(f.lmax)[:, None]
    order = torch.arange(f.mmax)[None, :]
    coef = coef * (degree >= order)[None, :, :, None]
    coef[:, :, 0] = coef[:, :, 0].real.to(coef.dtype)
    return coef


def test_legendre_es_ortonormal():
    x, w = np.polynomial.legendre.leggauss(64)
    p = legendre(12, 12, x)
    gram = np.einsum("mlh,mkh,h->mlk", p, p, w)
    for m in range(12):
        assert np.allclose(gram[m, m:, m:], np.eye(12 - m), atol=1e-10)
        assert np.allclose(p[m, :m], 0.0)


def test_la_transformada_esferica_vuelve_a_los_mismos_coeficientes():
    synthesis, analysis = sht_matrices(LAT, 16, 16)
    for m in range(16):
        assert np.allclose(analysis[m, m:] @ synthesis[m, m:].T, np.eye(16 - m), atol=1e-10)
    f = SphericalFilter(3, 1, LAT, 32)
    coef = random_spectrum(f, 3)
    grid = f.to_grid(coef)
    assert grid.shape == (1, 16, 32, 3)
    assert torch.allclose(f.to_spectrum(grid), coef, atol=1e-4)
    with pytest.raises(ValueError):
        sht_matrices(LAT, 17, 16)


def test_un_campo_que_va_de_polo_a_polo_es_un_solo_armonico_y_para_la_fft_plana_es_un_salto():
    f = SphericalFilter(1, 1, LAT, 32)
    field = torch.from_numpy(np.repeat(np.sin(np.deg2rad(LAT))[:, None], 32, axis=1)).float()
    sphere = f.to_spectrum(field[None, :, :, None]).abs().square()
    flat = torch.fft.rfft2(field, norm="ortho").abs().square()
    assert float(sphere.max() / sphere.sum()) > 0.999
    assert float(flat.max() / flat.sum()) < 0.5


def test_el_filtro_respeta_las_simetrias_de_la_esfera():
    torch.manual_seed(0)
    f = SphericalFilter(8, 2, LAT, 32)
    with torch.no_grad():
        f.gain.normal_()
        f.weight.normal_()
    x = torch.randn(2, 16, 32, 8)
    assert torch.allclose(f(torch.roll(x, 5, dims=2)), torch.roll(f(x), 5, dims=2), atol=1e-4)
    assert torch.allclose(f(torch.flip(x, dims=[1])), torch.flip(f(x), dims=[1]), atol=1e-4)


def test_el_filtro_no_mezcla_grados_y_trata_igual_a_todos_los_ordenes():
    torch.manual_seed(1)
    f = SphericalFilter(1, 1, LAT, 32)
    with torch.no_grad():
        f.gain.normal_()
    respuesta = {}
    for degree, order in ((5, 1), (5, 3), (6, 1)):
        coef = torch.zeros(1, f.lmax, f.mmax, 1, dtype=torch.complex64)
        coef[0, degree, order, 0] = 1.0
        x = f.to_grid(coef)
        out = f.to_spectrum(f(x) - x)
        cell = out[0, degree, order, 0]
        assert torch.allclose(out.abs().sum(), cell.abs(), atol=1e-4)
        respuesta[degree, order] = cell
    assert torch.allclose(respuesta[5, 1], respuesta[5, 3], atol=1e-4)
    assert not torch.allclose(respuesta[5, 1], respuesta[6, 1], atol=1e-3)


def test_sfno_arranca_como_persistencia_y_se_guarda(store, tmp_path):
    model = Forecaster.from_store(store, TINY).eval()
    x = torch.randn(2, len(store.names), 32, 64)
    f = torch.randn(2, N_DYNAMIC, 32, 64)
    assert torch.allclose(model.step(x, f), x)
    with torch.no_grad():
        model.net.head.weight.normal_(0, 0.05)
    save_forecaster(tmp_path / "sfno.pt", model)
    again, _ = load_forecaster(tmp_path / "sfno.pt")
    assert isinstance(again.cfg, SFNOConfig)
    assert torch.allclose(again.step(x, f), model.step(x, f), atol=1e-6)
    assert not any("synthesis" in k or "analysis" in k for k in model.state_dict())
    assert isinstance(model_config(AFNOConfig().to_dict()), AFNOConfig)
    assert isinstance(model_config(TINY.to_dict()), SFNOConfig)
    with pytest.raises(ValueError):
        model_config({"arch": "grafo"})


def test_sfno_entrena_y_se_evalua_igual_que_la_afno(store, tmp_path):
    cfg = TrainConfig(
        data_dir=str(store.root),
        train_range=("2018-01-01", "2018-02-28T18"),
        val_range=("2018-03-01", "2018-03-31T18"),
        model=TINY.to_dict(),
        stages=[{"rollout": 1, "epochs": 1, "lr": 1e-3}, {"rollout": 2, "epochs": 1, "lr": 1e-4, "loss": "crps", "members": 2}],
        batch_size=4,
        num_workers=0,
        steps_per_epoch=2,
        val_batches=1,
        warmup_steps=2,
        amp=False,
        device="cpu",
        out_dir=str(tmp_path / "sfno"),
    )
    model, extra = load_forecaster(train(cfg))
    assert isinstance(model.cfg, SFNOConfig) and model.stochastic and "val_crps" in extra
    result = evaluate([model], store, "2018-03-01", "2018-03-25", steps=4, every=8, ens=EnsembleConfig(members=4, batch=4), verbose=False, bootstrap=20, event_metrics=False)
    assert np.isfinite(np.asarray(result["crps"])).all() and result["inits"] > 1


def test_cada_config_arma_su_red(store):
    archs = {}
    for path in sorted((ROOT / "configs").glob("*.yaml")):
        cfg = TrainConfig.from_yaml(path)
        model = Forecaster.from_store(store, model_config(cfg.model))
        assert model.net(torch.zeros(1, model.net.embed.in_channels, 32, 64)).shape == (1, len(store.names), 32, 64)
        archs[path.stem] = type(model.cfg).__name__
    assert archs["principal"] == "AFNOConfig" and archs["sfno"] == "SFNOConfig"
