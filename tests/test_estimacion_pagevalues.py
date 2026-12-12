"""Pruebas del estimador de PageValues."""

import numpy as np
import pandas as pd
import pytest

from estimacion_pagevalues import (
    preparar_historial,
    estimar_pagevalue,
    completar_pagevalues,
)


@pytest.fixture
def historial():
    return pd.DataFrame({
        "pagina": ["/producto", "/inicio"],
        "sesiones_historicas": [10, 30],
        "sesiones_compradoras": [2, 0],
        "ingresos_asociados": [100.0, 0.0],
    })


def test_calculo_historial(historial):
    paginas, referencia = preparar_historial(historial)

    assert referencia == pytest.approx(2.5)
    assert paginas["/producto"] == pytest.approx(4.375)
    assert paginas["/inicio"] == pytest.approx(1.25)


def test_estimacion_sesion(historial):
    paginas, referencia = preparar_historial(historial)

    resultado = estimar_pagevalue(
        ["/producto", "/inicio"],
        paginas,
        referencia,
    )

    assert resultado == pytest.approx(2.8125)


def test_paginas_repetidas(historial):
    paginas, referencia = preparar_historial(historial)

    resultado = estimar_pagevalue(
        ["/producto", "/producto", "/inicio"],
        paginas,
        referencia,
    )

    assert resultado == pytest.approx(2.8125)


def test_pagina_desconocida(historial):
    paginas, referencia = preparar_historial(historial)

    resultado = estimar_pagevalue(
        ["/pagina-nueva"],
        paginas,
        referencia,
    )

    assert resultado == pytest.approx(referencia)


def test_limpieza_url(historial):
    paginas, referencia = preparar_historial(historial)

    resultado = estimar_pagevalue(
        ["/producto?campana=1#detalle"],
        paginas,
        referencia,
    )

    assert resultado == pytest.approx(4.375)


def test_exclusion_pago(historial):
    paginas, referencia = preparar_historial(historial)

    resultado = estimar_pagevalue(
        ["/producto", "/checkout"],
        paginas,
        referencia,
    )

    assert resultado == pytest.approx(4.375)


def test_sesion_sin_paginas(historial):
    paginas, referencia = preparar_historial(historial)

    resultado = estimar_pagevalue(
        [],
        paginas,
        referencia,
    )

    assert np.isnan(resultado)


def test_historial_invalido(historial):
    historial.loc[0, "sesiones_historicas"] = 0

    with pytest.raises(ValueError):
        preparar_historial(historial)


def test_completar_csv(historial):
    paginas, referencia = preparar_historial(historial)

    sesiones = pd.DataFrame({
        "paginas_visitadas": [
            "/producto|/inicio",
            "/pagina-nueva",
        ]
    })

    resultado = completar_pagevalues(
        sesiones,
        paginas,
        referencia,
    )

    np.testing.assert_allclose(
        resultado["PageValues"],
        [2.8125, 2.5],
    )

    assert "PageValues" not in sesiones.columns


def test_no_sobrescribir_pagevalues(historial):
    paginas, referencia = preparar_historial(historial)

    sesiones = pd.DataFrame({
        "paginas_visitadas": ["/producto"],
        "PageValues": [10.0],
    })

    with pytest.raises(ValueError):
        completar_pagevalues(
            sesiones,
            paginas,
            referencia,
        )