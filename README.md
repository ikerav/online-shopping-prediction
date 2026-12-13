# NEXUS — Conversion Intelligence

Proyecto de Inteligencia Artificial en las Organizaciones (UC3M, 2026/2027).

Predicción de la intención de compra en tiendas online mediante Machine Learning. El proyecto compara diferentes modelos, analiza su interpretabilidad y explora su utilidad empresarial mediante una aplicación interactiva de apoyo a la toma de decisiones.

## Memoria técnica

La [memoria del proyecto](docs/Memoria_NEXUS.pdf) recoge
la metodología, los experimentos, la evaluación de los
modelos y el caso de aplicación empresarial de NEXUS.

## Contenido

Los notebooks recogen las distintas fases del proyecto:

- `01`: Análisis exploratorio de los datos.
- `02`: Comparación y optimización de modelos.
- `03`: Ingeniería de características y experimentos.
- `04`: Interpretabilidad mediante SHAP.
- `05`: Evaluación y selección inicial del modelo.
- `06`: Aproximación a PageValues mediante Google Analytics 4.
- `07`: Reducción de dimensionalidad, regularización y selección definitiva del modelo.

## Resultados

El modelo seleccionado es Random Forest, con un Average Precision de 0.7570, un ROC AUC de 0.9342 y un F1-score de 0.6890 en el conjunto de prueba.

Tras la defensa del proyecto realizamos nuevos experimentos que nos permitieron reducir de 17 a 8 las variables de entrada, manteniendo un rendimiento similar y reduciendo los indicios de sobreajuste.

## Instalación y ejecución

Se recomienda utilizar Python 3.14.

1. Clonar el repositorio:

   ```bash
   git clone https://github.com/ikerav/online-shopping-prediction.git
   cd online-shopping-prediction
   ```

2. Crear un entorno virtual:

   ```bash
   python -m venv .venv
   ```

3. Activar el entorno virtual:

   Linux y macOS:

   ```bash
   source .venv/bin/activate
   ```

   Windows (PowerShell):

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

4. Instalar las dependencias:

   ```bash
   python -m pip install -r requirements.txt
   ```

5. Ejecutar la aplicación:

   ```bash
   python -m streamlit run app.py
   ```

La aplicación se abrirá en el navegador (http://localhost:8501).

El modelo entrenado y los conjuntos de datos están incluidos en el repositorio. No es necesario ejecutar los notebooks ni descargar datos adicionales para probar la aplicación.

## Aplicación

NEXUS dispone de dos funcionalidades principales:

- **Analizar sesión:** estimar la intención de compra de una sesión individual y explicar la predicción mediante SHAP. Se incluyen ejemplos preconfigurados.
- **Priorizar sesiones:** analizar múltiples sesiones mediante un archivo CSV y generar un ranking según su probabilidad estimada de compra, con filtros, explicaciones SHAP y exportación de resultados. Puede probarse con `data/raw/online_shoppers_intention.csv`.

Ambas herramientas permiten introducir directamente PageValues o estimarlo a partir del historial de navegación y compras del negocio y las páginas visitadas durante la sesión.

El estimador puede probarse con `data/raw/ga4_page_history.csv`. Su uso en las predicciones tiene carácter experimental, ya que todavía no se ha validado como sustituto del PageValues original. Para probar la estimación masiva se incluye un CSV de sesiones simuladas en `data/examples/sesiones_ejemplo_ga4.csv`.

Para reproducir el caso de uso empresarial de la memoria se incluyen
dos CSV con datos simulados de NORDAY en `data/examples/caso_empresarial/`.
Estos permiten probar la estimación de PageValues y la priorización
de 100 sesiones.

## Reproducción de los experimentos

Los notebooks se encuentran en `notebooks/` y pueden ejecutarse utilizando el entorno virtual creado anteriormente como kernel.

El notebook 05 genera el modelo original de 17 variables y el notebook 07 genera el modelo definitivo de 8 variables utilizado por NEXUS. Para reproducir el análisis completo de interpretabilidad del notebook 04, deben haberse generado previamente ambos modelos.

El notebook 06 utiliza los datos de GA4 ya extraídos; la consulta SQL original está disponible en `queries/`.

## Pruebas

```bash
python -m pytest tests/ -v
```

El proyecto cuenta con 27 pruebas automatizadas de validación de datos, priorización de sesiones, estimación de PageValues e integración con el modelo.

## Fuentes de datos

- [Online Shoppers Purchasing Intention — UCI Machine Learning Repository](https://doi.org/10.24432/C5F88Q). Dataset principal del proyecto.
- [Google Analytics 4 — BigQuery Sample Dataset](https://developers.google.com/analytics/bigquery/web-ecommerce-demo-dataset). Utilizado para desarrollar una aproximación alternativa a PageValues.