# Sistema de Agrupamiento de Transporte

Proyecto de aprendizaje no supervisado aplicado al análisis de patrones de circulación vehicular.

## Objetivo
Identificar grupos de registros con características similares mediante el algoritmo K-Means.

## Datos
Se utiliza un conjunto de 1.800 registros sintéticos de transporte. No son mediciones reales.

## Variables
Hora, vehículos por hora, velocidad promedio, capacidad vial, accidentes, vía, día de la semana y clima.

La variable nivel_congestion se conserva en el CSV original, pero se excluye del entrenamiento.

## Algoritmo
K-Means con tres agrupamientos. Se utilizan normalización de variables numéricas y codificación de variables categóricas.

## Evaluación
Se generan el método del codo y el coeficiente Silhouette para analizar la calidad de los agrupamientos.

## Ejecución
Instalar dependencias:
pip install -r requirements.txt

Ejecutar:
python main.py

## Resultados
Los gráficos, perfiles y datos agrupados se guardan en la carpeta resultados.
