# Modelo basado en agentes de A Coruña

Este proyecto simula la evolución socioecológica de comunidades de vecinos en A Coruña. El modelo crea ciudadanos, viviendas y comunidades a partir de datos de edificios, barrios, renta, precios por m2 y accesibilidad al reciclaje. Durante la simulación, los ciudadanos actualizan sus preferencias, pagan costes mensuales, votan medidas comunitarias y pueden mudarse si su satisfacción es baja.

## Requisitos

El proyecto está escrito en Python y usa principalmente Mesa, pandas, NumPy y Matplotlib.

Se recomienda usar un entorno virtual e instalar las dependencias indicadas en el **requirements.txt**:

```powershell
pip install -r requirements.txt
```

## Archivos necesarios

Para ejecutar el modelo deben estar en la carpeta del proyecto estos archivos de entrada:

```text
parametros_simulacion.json
edificios_con_barrio_completo.csv
score_ecologico_final.csv
accesibilidad_reciclaje_por_barrio.csv
renta_estimada_barrios.csv
plantilla_precios_barrios.csv
```

El archivo `parametros_simulacion.json` controla la configuración del modelo. Los demás CSV contienen los datos de edificios, barrios, precios, renta y accesibilidad al reciclaje.

## Cómo ejecutar la simulación

Desde la carpeta raíz del proyecto:

```powershell
python main.py
```

El programa hace lo siguiente:

- Carga la configuración desde `parametros_simulacion.json`.
- Carga los datos de barrios y edificios.
- Crea comunidades, viviendas y ciudadanos.
- Ejecuta la simulación durante el número de días configurado.
- Guarda CSV y gráficas en la carpeta indicada por `output_dir`.

Por defecto, las salidas se guardan en:

```text
salidas_modelo/
```

## Cómo cambiar los parámetros del modelo

Los parámetros se cambian editando `parametros_simulacion.json`. No hace falta modificar `main.py`, `model.py` ni `agents.py` para probar escenarios distintos.

Importante: aunque el archivo se llama `.json`, este proyecto permite comentarios con `//` porque `config.py` los elimina antes de cargar la configuración.

Después de cambiar cualquier parámetro, vuelve a ejecutar:

```powershell
python main.py
```