import re
from urllib.parse import urlsplit

import numpy as np
import pandas as pd


M = 30

PATRON_EXCLUSION = (
    r"(?:^|/)(?:checkout|payment|revieworder|"
    r"ordercompleted|orderconfirmation|confirmation|"
    r"order-confirmation|thankyou|thank-you)"
    r"(?:\.html)?(?:/|$)"
)


def limpiar_url(url):
    """Elimina parámetros y fragmentos de una URL."""
    return re.sub(r"[?#].*$", "", url.strip())


def pagina_excluida(url):
    """Comprueba si la página pertenece al proceso de pago."""
    return bool(
        re.search(PATRON_EXCLUSION, urlsplit(url).path.lower())
    )


def preparar_historial(datos):
    """Calcula los valores históricos ajustados de las páginas."""

    columnas = [
        "pagina",
        "sesiones_historicas",
        "sesiones_compradoras",
        "ingresos_asociados",
    ]

    faltantes = [c for c in columnas if c not in datos.columns]

    if faltantes:
        raise ValueError(
            "Faltan columnas en el historial: "
            + ", ".join(faltantes)
        )

    datos = datos[columnas].copy()

    if datos.empty or datos.isna().any().any():
        raise ValueError("El historial está vacío o contiene valores ausentes.")

    datos["pagina"] = datos["pagina"].astype(str)

    if datos["pagina"].str.strip().eq("").any():
        raise ValueError("El historial contiene páginas vacías.")

    if datos["pagina"].duplicated().any():
        raise ValueError("El historial contiene páginas duplicadas.")

    for columna in columnas[1:]:
        valores = pd.to_numeric(datos[columna], errors="coerce")

        if (
            valores.isna().any()
            or not np.isfinite(valores).all()
            or (valores < 0).any()
        ):
            raise ValueError(f"Valores incorrectos en {columna}.")

        if columna != "ingresos_asociados" and (valores % 1 != 0).any():
            raise ValueError(f"{columna} debe contener números enteros.")

        datos[columna] = valores

    if (datos["sesiones_historicas"] <= 0).any():
        raise ValueError("Las sesiones históricas deben ser positivas.")

    if (
        datos["sesiones_compradoras"]
        > datos["sesiones_historicas"]
    ).any():
        raise ValueError("Hay más sesiones compradoras que históricas.")

    # Excluir páginas relacionadas con el pago.
    datos = datos.loc[
        ~datos["pagina"].map(pagina_excluida)
    ].copy()

    if datos.empty:
        raise ValueError("No quedan páginas válidas en el historial.")

    # Referencia ponderada por las visitas a páginas.
    valor_referencia = (
        datos["ingresos_asociados"].sum()
        / datos["sesiones_historicas"].sum()
    )

    datos["Valor_ajustado"] = (
        datos["ingresos_asociados"] + M * valor_referencia
    ) / (
        datos["sesiones_historicas"] + M
    )

    diccionario_paginas = datos.set_index(
        "pagina"
    )["Valor_ajustado"].to_dict()

    return diccionario_paginas, float(valor_referencia)


def estimar_pagevalue(paginas_visitadas, historial, referencia):
    """Estima PageValues a partir de las páginas de una sesión."""

    paginas = [
        limpiar_url(url)
        for url in paginas_visitadas
        if url.strip()
    ]

    paginas = list(dict.fromkeys(paginas))

    paginas = [
        pagina for pagina in paginas
        if pagina and not pagina_excluida(pagina)
    ]

    if not paginas:
        return np.nan

    valores = [
        historial.get(pagina, referencia)
        for pagina in paginas
    ]

    return float(np.mean(valores))


def completar_pagevalues(sesiones, historial, referencia):
    """Incorpora el PageValues estimado al CSV de sesiones."""

    if "paginas_visitadas" not in sesiones.columns:
        raise ValueError("Falta la columna paginas_visitadas.")

    if "PageValues" in sesiones.columns:
        raise ValueError("El CSV ya contiene PageValues.")

    resultado = sesiones.copy()

    resultado["PageValues"] = (
        resultado["paginas_visitadas"]
        .fillna("")
        .astype(str)
        .map(
            lambda paginas: estimar_pagevalue(
                paginas.split("|"),
                historial,
                referencia,
            )
        )
    )

    if resultado["PageValues"].isna().any():
        cantidad = resultado["PageValues"].isna().sum()

        raise ValueError(
            f"{cantidad} sesiones no contienen páginas válidas."
        )

    return resultado