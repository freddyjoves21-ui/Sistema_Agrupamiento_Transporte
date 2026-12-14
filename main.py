import os
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline
from sklearn.metrics import silhouette_score

warnings.filterwarnings("ignore")

# 1. CARGA DE DATOS
print("\n" + "="*65)
print(" SISTEMA DE AGRUPAMIENTO DE PATRONES DE TRANSITO")
print(" APRENDIZAJE NO SUPERVISADO - ALGORITMO K-MEANS")
print("="*65)

datos = pd.read_csv("datos_transporte.csv")
print(f"\nRegistros cargados: {len(datos)}")

# 2. SELECCION DE VARIABLES
# Se excluye nivel_congestion porque es una etiqueta conocida.
variables_numericas = [
    "hora",
    "vehiculos_hora",
    "velocidad_promedio",
    "capacidad_via",
    "accidentes"
]

variables_categoricas = [
    "via",
    "dia_semana",
    "clima"
]

X = datos[variables_numericas + variables_categoricas].copy()

# 3. PREPROCESAMIENTO
preprocesamiento = ColumnTransformer(
    transformers=[
        ("numericas", StandardScaler(), variables_numericas),
        ("categoricas", OneHotEncoder(handle_unknown="ignore"), variables_categoricas)
    ]
)

# 4. METODO DEL CODO Y SILHOUETTE
print("\nEvaluando diferentes cantidades de agrupamientos...")

datos_transformados = preprocesamiento.fit_transform(X)

inercia = []
puntuaciones = []
valores_k = range(2, 8)

for k in valores_k:
    modelo_prueba = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )
    etiquetas = modelo_prueba.fit_predict(datos_transformados)
    inercia.append(modelo_prueba.inertia_)
    puntuaciones.append(
        silhouette_score(datos_transformados, etiquetas)
    )
    print(f"K={k}: Silhouette={puntuaciones[-1]:.4f}")

# Graficos de evaluacion
plt.figure(figsize=(9, 5))
plt.plot(list(valores_k), inercia, marker="o")
plt.title("Metodo del codo - Seleccion de agrupamientos")
plt.xlabel("Numero de clusters (K)")
plt.ylabel("Inercia")
plt.grid(True)
plt.tight_layout()
plt.savefig("resultados/metodo_codo.png", dpi=150)
plt.close()

plt.figure(figsize=(9, 5))
plt.plot(list(valores_k), puntuaciones, marker="o")
plt.title("Evaluacion Silhouette")
plt.xlabel("Numero de clusters (K)")
plt.ylabel("Coeficiente Silhouette")
plt.grid(True)
plt.tight_layout()
plt.savefig("resultados/evaluacion_silhouette.png", dpi=150)
plt.close()

# 5. MODELO DEFINITIVO K=3
print("\nEntrenando modelo definitivo con K=3...")

modelo = Pipeline([
    ("preprocesamiento", preprocesamiento),
    ("kmeans", KMeans(
        n_clusters=3,
        random_state=42,
        n_init=10
    ))
])

modelo.fit(X)
datos["cluster"] = modelo.predict(X)

# 6. EVALUACION DEL MODELO
silhouette = silhouette_score(
    modelo.named_steps["preprocesamiento"].transform(X),
    datos["cluster"]
)

print(f"\nCoeficiente Silhouette del modelo: {silhouette:.4f}")

# 7. PERFIL DE LOS CLUSTERS
perfil = datos.groupby("cluster").agg(
    cantidad_registros=("cluster", "size"),
    vehiculos_promedio=("vehiculos_hora", "mean"),
    velocidad_promedio=("velocidad_promedio", "mean"),
    capacidad_promedio=("capacidad_via", "mean"),
    hora_promedio=("hora", "mean"),
    accidentes_promedio=("accidentes", "mean")
).round(2)

print("\nPERFIL DE LOS AGRUPAMIENTOS:")
print(perfil)

perfil.to_csv("resultados/resumen_clusters.csv", encoding="utf-8-sig")
datos.to_csv("resultados/datos_agrupados.csv", index=False, encoding="utf-8-sig")

# 8. GRAFICO DE AGRUPAMIENTOS
plt.figure(figsize=(10, 6))

for cluster in sorted(datos["cluster"].unique()):
    grupo = datos[datos["cluster"] == cluster]
    plt.scatter(
        grupo["vehiculos_hora"],
        grupo["velocidad_promedio"],
        label=f"Cluster {cluster}",
        alpha=0.6
    )

plt.title("Agrupamiento de patrones de circulacion vehicular")
plt.xlabel("Vehiculos por hora")
plt.ylabel("Velocidad promedio")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("resultados/grafico_clusters.png", dpi=150)
plt.close()

# 9. GUARDAR MODELO
joblib.dump(modelo, "modelo_kmeans.joblib")

# 10. REPORTE DE RESULTADOS
with open("resultados/reporte_resultados.txt", "w", encoding="utf-8") as archivo:
    archivo.write("RESULTADOS DEL MODELO K-MEANS\n")
    archivo.write("="*45 + "\n")
    archivo.write(f"Registros analizados: {len(datos)}\n")
    archivo.write("Numero de clusters: 3\n")
    archivo.write(f"Coeficiente Silhouette: {silhouette:.4f}\n\n")
    archivo.write("PERFIL DE LOS CLUSTERS:\n")
    archivo.write(perfil.to_string())

# 11. PRUEBA DE FUNCIONAMIENTO
print("\nPRUEBA DE FUNCIONAMIENTO:")
print(f"Registros agrupados: {datos['cluster'].notna().sum()}")
print(f"Clusters identificados: {datos['cluster'].nunique()}")
print(f"Valores nulos en las variables: {X.isna().sum().sum()}")

print("\nARCHIVOS GENERADOS:")
print("- modelo_kmeans.joblib")
print("- resultados/metodo_codo.png")
print("- resultados/evaluacion_silhouette.png")
print("- resultados/grafico_clusters.png")
print("- resultados/resumen_clusters.csv")
print("- resultados/datos_agrupados.csv")
print("- resultados/reporte_resultados.txt")

print("\nPROCESO FINALIZADO CORRECTAMENTE.")
print("="*65)
