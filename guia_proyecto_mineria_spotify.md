# Guía completa de implementación: Segmentación de canciones de Spotify mediante clustering

**Universidad Nacional de Colombia — Minería de Datos 2026-1**  
**Integrantes:** Fernando Novoa, Eduar Méndez, Leticia Martínez, Saidy Bonilla  
**Profesora:** Elizabeth León Guzmán

---

## Índice

1. [Estado actual del proyecto y diagnóstico](#1-estado-actual-del-proyecto-y-diagnóstico)
2. [Paso 1 — Corrección del preprocesamiento existente](#2-paso-1--corrección-del-preprocesamiento-existente)
3. [Paso 2 — Transformaciones avanzadas de variables](#3-paso-2--transformaciones-avanzadas-de-variables)
4. [Paso 3 — Construcción del dataset final para clustering](#4-paso-3--construcción-del-dataset-final-para-clustering)
5. [Paso 4 — Análisis de multicolinealidad y PCA](#5-paso-4--análisis-de-multicolinealidad-y-pca)
6. [Paso 5 — Determinación del número óptimo de clusters K](#6-paso-5--determinación-del-número-óptimo-de-clusters-k)
7. [Paso 6 — Entrenamiento del modelo de clustering](#7-paso-6--entrenamiento-del-modelo-de-clustering)
8. [Paso 7 — Validación cuantitativa de los clusters](#8-paso-7--validación-cuantitativa-de-los-clusters)
9. [Paso 8 — Interpretación semántica de los clusters](#9-paso-8--interpretación-semántica-de-los-clusters)
10. [Paso 9 — Visualización final con UMAP](#10-paso-9--visualización-final-con-umap)
11. [Paso 10 — Modelo alternativo con GMM (opcional pero recomendado)](#11-paso-10--modelo-alternativo-con-gmm-opcional-pero-recomendado)
12. [Checklist final antes de entregar](#12-checklist-final-antes-de-entregar)
13. [Resumen de decisiones metodológicas para el informe](#13-resumen-de-decisiones-metodológicas-para-el-informe)

---

## 1. Estado actual del proyecto y diagnóstico

### Lo que ya está bien hecho

- Eliminación de duplicados por `track_id` (correcto)
- Filtro de duración entre 1 y 8 minutos (correcto)
- Eliminación de 67 filas con `loudness > 0 dB` (correcto)
- Filtro de `speechiness > 0.9` para excluir podcasts (correcto, aunque el umbral 0.66 de Kaggle sería más conservador)
- Filtro de `tempo > 0` (correcto)
- Matriz de correlación y covarianza (correcto)
- Scatter plot valence vs energy (correcto)
- Histogramas de distribución (correcto)

### Problemas críticos identificados

| Problema | Impacto | Prioridad |
|---|---|---|
| `duration_ms` en `df_model` sin escalar | Domina la distancia euclidiana | Crítica |
| `popularity` en `df_model` | Agrupa por comercialidad, no por mood | Alta |
| `MinMaxScaler` en lugar de `StandardScaler` | Sensible a outliers, comprime distribuciones sesgadas | Crítica |
| Variables categóricas (`key`, `mode`, `time_signature`) descartadas sin Circular Encoding | Pérdida de información armónica | Media |
| Sin transformación logarítmica para variables sesgadas | `instrumentalness`, `speechiness`, `liveness` mal representadas | Alta |
| Sin análisis de asimetría (skewness) formal | No hay criterio objetivo para transformaciones | Alta |
| Sin análisis VIF de multicolinealidad | No se justifica formalmente el uso de PCA | Media |
| `n_components` de PCA no definido con criterio | Puede perder o incluir demasiada varianza | Crítica |
| Scaler aplicado antes del `df_model` final | Los parámetros del scaler son incorrectos | Alta |
| Sin reproducibilidad (`random_state`) consistente | Resultados no reproducibles | Media |
| Desbalance de géneros no analizado | Sesgo en densidad del espacio acústico | Media |

---

## 2. Paso 1 — Corrección del preprocesamiento existente

### 1.1 Librerías necesarias para todo el proyecto

```python
# Instalar si no están disponibles
# !pip install umap-learn yellowbrick statsmodels

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.manifold import TSNE
from scipy.stats import skew, mannwhitneyu
from statsmodels.stats.outliers_influence import variance_inflation_factor

import umap
import warnings
warnings.filterwarnings('ignore')

# Semilla global para reproducibilidad — IMPORTANTE
np.random.seed(42)
```

### 1.2 Recargar datos limpios desde el punto donde quedaron

> **Importante:** ejecutar desde el inicio del notebook hasta el filtro de `tempo > 0`, que es donde el dataset quedó en buen estado. Los pasos del scaler MinMax deben omitirse o rehacerse.

```python
# El df debe tener estas columnas después de la limpieza básica:
# artists, popularity, duration_ms, explicit, danceability, energy, key,
# loudness, mode, speechiness, acousticness, instrumentalness, liveness,
# valence, tempo, time_signature, track_genre

print(f"Shape del dataset limpio: {df.shape}")
print(f"Columnas: {df.columns.tolist()}")

# Verificar que NO se haya aplicado MinMaxScaler todavía
print(f"\nRango de loudness (debe ser negativo): {df['loudness'].min():.2f} a {df['loudness'].max():.2f}")
print(f"Rango de tempo (debe ser BPM reales): {df['tempo'].min():.1f} a {df['tempo'].max():.1f}")
```

### 1.3 Verificar y analizar desbalance de géneros

```python
# Analizar distribución de géneros ANTES de construir df_model
genre_counts = df['track_genre'].value_counts()

print("=== Distribución de géneros ===")
print(genre_counts.describe())
print(f"\nGéneros con menos de 200 canciones: {(genre_counts < 200).sum()}")
print(f"Géneros con más de 1000 canciones: {(genre_counts > 1000).sum()}")
print(f"Ratio max/min: {genre_counts.max() / genre_counts.min():.1f}x")

# Visualización
fig, axes = plt.subplots(1, 2, figsize=(16, 5))
genre_counts.head(20).plot(kind='bar', ax=axes[0], color='steelblue')
axes[0].set_title('Top 20 géneros por número de canciones')
axes[0].set_xlabel('Género')
axes[0].set_ylabel('Número de canciones')
axes[0].tick_params(axis='x', rotation=45)

genre_counts.plot(kind='hist', bins=30, ax=axes[1], color='steelblue')
axes[1].set_title('Distribución del tamaño de géneros')
axes[1].set_xlabel('Canciones por género')
plt.tight_layout()
plt.show()

# Decisión: si el ratio max/min es > 10x, considerar submuestreo estratificado
MAX_POR_GENERO = 700  # Ajustar según análisis anterior

df_balanceado = (df.groupby('track_genre', group_keys=False)
                   .apply(lambda g: g.sample(min(len(g), MAX_POR_GENERO), random_state=42)))

print(f"\nDataset original: {len(df):,} canciones")
print(f"Dataset balanceado (máx {MAX_POR_GENERO}/género): {len(df_balanceado):,} canciones")
print("Usar df_balanceado para clustering si el ratio fue > 10x")
```

---

## 3. Paso 2 — Transformaciones avanzadas de variables

### 2.1 Análisis formal de asimetría (skewness)

```python
# Seleccionar solo variables numéricas que irán al modelo
variables_numericas = ['danceability', 'energy', 'loudness', 'speechiness',
                       'acousticness', 'instrumentalness', 'liveness',
                       'valence', 'tempo']

# Calcular asimetría
skewness_df = pd.DataFrame({
    'variable': variables_numericas,
    'skewness': [skew(df[col].dropna()) for col in variables_numericas],
    'media': [df[col].mean() for col in variables_numericas],
    'mediana': [df[col].median() for col in variables_numericas]
}).sort_values('skewness', ascending=False)

print("=== Análisis de asimetría ===")
print(skewness_df.to_string(index=False))
print("\nInterpretación:")
print("  |skewness| > 1  → asimetría fuerte → transformación logarítmica recomendada")
print("  |skewness| 0.5–1 → asimetría moderada → transformación de raíz cuadrada")
print("  |skewness| < 0.5 → aproximadamente normal → sin transformación")

# Visualizar distribuciones antes de transformar
fig, axes = plt.subplots(3, 3, figsize=(15, 12))
for i, col in enumerate(variables_numericas):
    ax = axes[i // 3][i % 3]
    ax.hist(df[col], bins=50, color='steelblue', alpha=0.7, edgecolor='white')
    ax.set_title(f'{col}\nskewness = {skew(df[col]):.2f}')
    ax.set_xlabel(col)
plt.suptitle('Distribuciones ANTES de transformaciones', fontsize=14, y=1.02)
plt.tight_layout()
plt.show()
```

### 2.2 Circular Encoding para variables cíclicas

```python
# key: 12 tonalidades en círculo cromático (0=C, 1=C#, ..., 11=B)
# time_signature: compases (1, 3, 4, 5, 7)
# Estas variables tienen estructura circular — C (0) y B (11) son adyacentes

# Convertir key de vuelta a numérico si fue mapeado a string
key_reverse = {'-': -1, 'C': 0, 'C#': 1, 'D': 2, 'D#': 3, 'E': 4, 'F': 5,
               'F#': 6, 'G': 7, 'G#': 8, 'A': 9, 'A#': 10, 'B': 11}
df['key_num'] = df['key'].map(key_reverse)

# Circular encoding para key (12 posiciones)
df['key_sin'] = np.sin(2 * np.pi * df['key_num'] / 12)
df['key_cos'] = np.cos(2 * np.pi * df['key_num'] / 12)

# Convertir time_signature a numérico si es string
df['time_sig_num'] = pd.to_numeric(df['time_signature'], errors='coerce').fillna(4)

# Circular encoding para time_signature (max 7)
df['time_sig_sin'] = np.sin(2 * np.pi * df['time_sig_num'] / 7)
df['time_sig_cos'] = np.cos(2 * np.pi * df['time_sig_num'] / 7)

# mode como binario simple (ya tiene estructura binaria real)
df['mode_bin'] = (df['mode'] == 'M').astype(int)

# Verificar
print("Circular encoding aplicado:")
print(df[['key', 'key_num', 'key_sin', 'key_cos']].head(5))
print(df[['time_signature', 'time_sig_num', 'time_sig_sin', 'time_sig_cos']].head(5))
```

### 2.3 Transformación logarítmica para variables sesgadas

```python
# Aplicar log(1+x) a variables con skewness fuerte (|skewness| > 1)
# Candidatas típicas: instrumentalness, speechiness, liveness

variables_log = ['instrumentalness', 'speechiness', 'liveness']

for col in variables_log:
    col_log = f'{col}_log'
    df[col_log] = np.log1p(df[col])
    skew_antes = skew(df[col])
    skew_despues = skew(df[col_log])
    print(f"{col}: skewness {skew_antes:.2f} → {skew_despues:.2f} (mejora: {abs(skew_antes) - abs(skew_despues):.2f})")

# Visualizar comparación antes/después
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for i, col in enumerate(variables_log):
    # Antes
    axes[0][i].hist(df[col], bins=50, color='coral', alpha=0.7, edgecolor='white')
    axes[0][i].set_title(f'{col}\nskewness = {skew(df[col]):.2f}')
    # Después
    axes[1][i].hist(df[f'{col}_log'], bins=50, color='steelblue', alpha=0.7, edgecolor='white')
    axes[1][i].set_title(f'{col}_log\nskewness = {skew(df[col + "_log"]):.2f}')

axes[0][0].set_ylabel('ANTES', fontsize=12)
axes[1][0].set_ylabel('DESPUÉS (log)', fontsize=12)
plt.suptitle('Efecto de la transformación logarítmica', fontsize=14)
plt.tight_layout()
plt.show()
```

### 2.4 Verificar variable `explicit`

```python
# ¿Las canciones explícitas tienen características acústicas distintas?
explicit_map = {'V': 1, 'F': 0}
df['explicit_bin'] = df['explicit'].map(explicit_map)

print("=== Comparación explícito vs no explícito ===")
comparacion = df.groupby('explicit')[['valence', 'energy', 'speechiness', 'danceability']].mean()
print(comparacion)

print("\n=== Test estadístico (Mann-Whitney U) ===")
for col in ['valence', 'energy', 'speechiness', 'danceability']:
    grupo_v = df[df['explicit'] == 'V'][col]
    grupo_f = df[df['explicit'] == 'F'][col]
    stat, p = mannwhitneyu(grupo_v, grupo_f, alternative='two-sided')
    significativo = 'SIGNIFICATIVO' if p < 0.05 else 'no significativo'
    print(f"  {col}: p-value = {p:.4f} → {significativo}")

# Si speechiness o danceability son significativos, incluir explicit_bin en el modelo
```

---

## 4. Paso 3 — Construcción del dataset final para clustering

### 3.1 Definir las variables que entran al modelo

```python
# VARIABLES QUE ENTRAN AL MODELO DE CLUSTERING
# -----------------------------------------------
# Justificación de inclusión/exclusión:
#
# INCLUIDAS (características acústicas que definen el mood):
#   danceability, energy, loudness, valence, tempo, acousticness
#   speechiness_log, instrumentalness_log, liveness_log
#   key_sin, key_cos, time_sig_sin, time_sig_cos, mode_bin
#
# EXCLUIDAS (justificación):
#   duration_ms   → no define el mood de una canción
#   popularity    → variable de mercado, no acústica
#   artists       → identificador, no feature
#   track_genre   → se usa SOLO para validación posterior (no entra al modelo)
#   explicit      → incluir solo si el test estadístico anterior fue significativo

columnas_modelo = [
    # Variables acústicas directas
    'danceability', 'energy', 'loudness', 'valence', 'tempo',
    'acousticness',
    # Variables con transformación logarítmica
    'instrumentalness_log', 'speechiness_log', 'liveness_log',
    # Variables cíclicas con Circular Encoding
    'key_sin', 'key_cos',
    'time_sig_sin', 'time_sig_cos',
    # Variable binaria
    'mode_bin'
]

# Opcional: agregar explicit_bin si el test fue significativo
# columnas_modelo.append('explicit_bin')

# Construir df_model usando el dataset balanceado o el original según análisis de géneros
df_model = df_balanceado[columnas_modelo].copy()  # cambiar por df si no se balanceó

# Eliminar filas con NaN
df_model = df_model.dropna()

print(f"Shape de df_model: {df_model.shape}")
print(f"Columnas: {df_model.columns.tolist()}")
print(f"\nNulos por columna:\n{df_model.isnull().sum()}")
print(f"\nEstadísticas:\n{df_model.describe().T[['mean','std','min','max']].round(3)}")
```

### 3.2 Estandarización con StandardScaler

```python
# StandardScaler: transforma cada variable a media=0, std=1
# Fórmula: x_scaled = (x - media) / desviacion_estandar
# Por qué no MinMaxScaler: es sensible a outliers y comprime distribuciones asimétricas

scaler = StandardScaler()
X_scaled = scaler.fit_transform(df_model)
X_scaled_df = pd.DataFrame(X_scaled, columns=df_model.columns, index=df_model.index)

# Verificar que el escalado fue correcto
print("=== Verificación del escalado ===")
print("Media de cada variable (debe ser ~0):")
print(X_scaled_df.mean().round(4))
print("\nDesviación estándar (debe ser ~1):")
print(X_scaled_df.std().round(4))
```

---

## 5. Paso 4 — Análisis de multicolinealidad y PCA

### 4.1 Análisis de multicolinealidad con VIF

```python
# VIF mide cuánto se puede predecir una variable a partir de las demás
# VIF > 5: multicolinealidad preocupante
# VIF > 10: multicolinealidad severa → candidata para eliminación o PCA

# Usar solo las variables directas (sin las transformadas cíclicas para el VIF)
variables_vif = ['danceability', 'energy', 'loudness', 'valence', 'tempo',
                 'acousticness', 'instrumentalness_log', 'speechiness_log', 'liveness_log']

X_vif = X_scaled_df[variables_vif]

vif_data = pd.DataFrame({
    'variable': variables_vif,
    'VIF': [variance_inflation_factor(X_vif.values, i) for i in range(len(variables_vif))]
}).sort_values('VIF', ascending=False)

print("=== Variance Inflation Factor (VIF) ===")
print(vif_data.to_string(index=False))
print("\nInterpretación:")
print("  VIF < 5  → sin multicolinealidad problemática")
print("  VIF 5-10 → multicolinealidad moderada → PCA recomendado")
print("  VIF > 10 → multicolinealidad severa   → PCA necesario")
```

### 4.2 PCA: análisis completo de varianza

```python
# Paso 1: ajustar PCA completo para ver toda la varianza
pca_full = PCA(n_components=None, random_state=42)
pca_full.fit(X_scaled)

varianza_por_componente = pca_full.explained_variance_ratio_
varianza_acumulada = np.cumsum(varianza_por_componente)

# Paso 2: Scree Plot + Varianza acumulada
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Scree Plot
n_total = len(varianza_por_componente)
axes[0].bar(range(1, n_total + 1), varianza_por_componente * 100, color='steelblue', alpha=0.7)
axes[0].set_xlabel('Componente principal')
axes[0].set_ylabel('Varianza explicada (%)')
axes[0].set_title('Scree Plot — Varianza por componente')
axes[0].set_xticks(range(1, n_total + 1))

# Varianza acumulada
axes[1].plot(range(1, n_total + 1), varianza_acumulada * 100, 'bo-', linewidth=2, markersize=6)
axes[1].axhline(y=80, color='orange', linestyle='--', label='80% varianza', alpha=0.8)
axes[1].axhline(y=90, color='red', linestyle='--', label='90% varianza', alpha=0.8)
axes[1].axhline(y=95, color='darkred', linestyle='--', label='95% varianza', alpha=0.8)
axes[1].set_xlabel('Número de componentes')
axes[1].set_ylabel('Varianza acumulada (%)')
axes[1].set_title('Varianza acumulada')
axes[1].legend()
axes[1].set_xticks(range(1, n_total + 1))
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# Determinar número óptimo de componentes
n_80 = np.argmax(varianza_acumulada >= 0.80) + 1
n_90 = np.argmax(varianza_acumulada >= 0.90) + 1
n_95 = np.argmax(varianza_acumulada >= 0.95) + 1

print(f"\nComponentes para 80% de varianza: {n_80}")
print(f"Componentes para 90% de varianza: {n_90}  ← RECOMENDADO")
print(f"Componentes para 95% de varianza: {n_95}")
print(f"\nDetalles por componente:")
for i, (var, cum) in enumerate(zip(varianza_por_componente[:10], varianza_acumulada[:10])):
    print(f"  PC{i+1}: {var*100:.1f}% individual, {cum*100:.1f}% acumulada")
```

### 4.3 Interpretación de componentes (Loadings)

```python
# Los loadings explican QUÉ SIGNIFICA cada componente principal
# Un loading alto positivo (+) = esa variable apunta en la dirección del componente
# Un loading alto negativo (-) = apunta en dirección opuesta

N_COMPONENTES = n_90  # usar el criterio del 90%

pca = PCA(n_components=N_COMPONENTES, random_state=42)
X_pca = pca.fit_transform(X_scaled)

loadings = pd.DataFrame(
    pca.components_.T,
    columns=[f'PC{i+1}' for i in range(N_COMPONENTES)],
    index=df_model.columns
)

print(f"=== Loadings de los primeros {min(N_COMPONENTES, 5)} componentes ===")
print(loadings.iloc[:, :5].round(3).to_string())

# Visualización de loadings
fig, axes = plt.subplots(1, min(N_COMPONENTES, 4), figsize=(18, 6))
if N_COMPONENTES == 1:
    axes = [axes]

for i in range(min(N_COMPONENTES, 4)):
    pc_loadings = loadings[f'PC{i+1}'].sort_values()
    colors = ['coral' if x < 0 else 'steelblue' for x in pc_loadings]
    pc_loadings.plot(kind='barh', ax=axes[i], color=colors)
    axes[i].set_title(f'PC{i+1} ({pca.explained_variance_ratio_[i]*100:.1f}% varianza)')
    axes[i].axvline(x=0, color='black', linewidth=0.5)
    axes[i].set_xlim(-1, 1)

plt.suptitle('Loadings por componente principal', fontsize=14)
plt.tight_layout()
plt.show()

# Nombrar intuitivamente cada componente según sus loadings
print("\n=== Interpretación sugerida de los componentes ===")
print("Analizar qué variables tienen loadings > 0.3 o < -0.3 en cada PC")
print("Ejemplo: si PC1 tiene energy(+), loudness(+), acousticness(-) → 'Intensidad Acústica'")
```

---

## 6. Paso 5 — Determinación del número óptimo de clusters K

```python
# Usar TRES métricas convergentes para elegir K
# No elegir K arbitrariamente

from yellowbrick.cluster import KElbowVisualizer, SilhouetteVisualizer

K_MIN = 3
K_MAX = 12

inertias = []
silhouettes = []
davies_bouldins = []
calinski_harabaszs = []

print("Calculando métricas para K=3 a K=12 (puede tardar unos minutos)...")

for k in range(K_MIN, K_MAX + 1):
    km = MiniBatchKMeans(
        n_clusters=k,
        init='k-means++',
        n_init=10,
        random_state=42,
        batch_size=1024
    )
    labels = km.fit_predict(X_pca)

    inertias.append(km.inertia_)
    silhouettes.append(silhouette_score(X_pca, labels, sample_size=10000, random_state=42))
    davies_bouldins.append(davies_bouldin_score(X_pca, labels))
    calinski_harabaszs.append(calinski_harabasz_score(X_pca, labels))

    print(f"  K={k}: Silhouette={silhouettes[-1]:.3f}, DB={davies_bouldins[-1]:.3f}, CH={calinski_harabaszs[-1]:.0f}")

# Visualización de las cuatro métricas
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
ks = range(K_MIN, K_MAX + 1)

axes[0,0].plot(ks, inertias, 'bo-', linewidth=2)
axes[0,0].set_title('Inercia (método del codo)')
axes[0,0].set_xlabel('K'); axes[0,0].set_ylabel('Inercia')
axes[0,0].grid(True, alpha=0.3)

axes[0,1].plot(ks, silhouettes, 'go-', linewidth=2)
axes[0,1].set_title('Coeficiente de Silueta (mayor = mejor)')
axes[0,1].set_xlabel('K'); axes[0,1].set_ylabel('Silueta')
axes[0,1].grid(True, alpha=0.3)

axes[1,0].plot(ks, davies_bouldins, 'ro-', linewidth=2)
axes[1,0].set_title('Índice Davies-Bouldin (menor = mejor)')
axes[1,0].set_xlabel('K'); axes[1,0].set_ylabel('Davies-Bouldin')
axes[1,0].grid(True, alpha=0.3)

axes[1,1].plot(ks, calinski_harabaszs, 'mo-', linewidth=2)
axes[1,1].set_title('Índice Calinski-Harabasz (mayor = mejor)')
axes[1,1].set_xlabel('K'); axes[1,1].set_ylabel('Calinski-Harabasz')
axes[1,1].grid(True, alpha=0.3)

# Marcar el K óptimo en cada gráfico
k_silhouette = K_MIN + np.argmax(silhouettes)
k_db = K_MIN + np.argmin(davies_bouldins)
k_ch = K_MIN + np.argmax(calinski_harabaszs)

axes[0,1].axvline(x=k_silhouette, color='red', linestyle='--', alpha=0.7, label=f'óptimo K={k_silhouette}')
axes[0,1].legend()
axes[1,0].axvline(x=k_db, color='red', linestyle='--', alpha=0.7, label=f'óptimo K={k_db}')
axes[1,0].legend()

plt.suptitle('Métricas de evaluación para selección de K', fontsize=14)
plt.tight_layout()
plt.show()

# Tabla resumen
metricas_df = pd.DataFrame({
    'K': list(ks),
    'Inercia': inertias,
    'Silhouette': silhouettes,
    'Davies-Bouldin': davies_bouldins,
    'Calinski-Harabasz': calinski_harabaszs
})
print("\n=== Tabla resumen de métricas ===")
print(metricas_df.to_string(index=False))

print(f"\n=== Recomendaciones ===")
print(f"  Mejor K por Silhouette:       K={k_silhouette} ({max(silhouettes):.3f})")
print(f"  Mejor K por Davies-Bouldin:   K={k_db} ({min(davies_bouldins):.3f})")
print(f"  Mejor K por Calinski-Harabasz: K={k_ch} ({max(calinski_harabaszs):.0f})")
print(f"\nSi las tres métricas convergen en el mismo K → ese es el K óptimo")
print(f"Si divergen → elegir el K donde más métricas coincidan,")
print(f"  priorizando interpretabilidad semántica")
```

---

## 7. Paso 6 — Entrenamiento del modelo de clustering

```python
# Después de analizar las métricas, elegir K
K_OPTIMO = k_silhouette  # ajustar según las métricas

print(f"Entrenando K-Means con K={K_OPTIMO}...")

kmeans_final = MiniBatchKMeans(
    n_clusters=K_OPTIMO,
    init='k-means++',
    n_init=10,
    random_state=42,
    batch_size=2048
)

labels_kmeans = kmeans_final.fit_predict(X_pca)

# Agregar etiqueta de cluster al dataframe original
df_resultado = df_balanceado.loc[df_model.index].copy()
df_resultado['cluster'] = labels_kmeans

# Distribución de canciones por cluster
cluster_counts = pd.Series(labels_kmeans).value_counts().sort_index()
print(f"\nDistribución de canciones por cluster:")
for k, n in cluster_counts.items():
    pct = n / len(labels_kmeans) * 100
    print(f"  Cluster {k}: {n:,} canciones ({pct:.1f}%)")

print(f"\n¿Clusters balanceados? (idealmente ninguno < 5% ni > 40%)")
print(f"  Mínimo: {cluster_counts.min()/len(labels_kmeans)*100:.1f}%")
print(f"  Máximo: {cluster_counts.max()/len(labels_kmeans)*100:.1f}%")
```

---

## 8. Paso 7 — Validación cuantitativa de los clusters

```python
# Métricas finales del modelo elegido
silh_final = silhouette_score(X_pca, labels_kmeans, sample_size=15000, random_state=42)
db_final = davies_bouldin_score(X_pca, labels_kmeans)
ch_final = calinski_harabasz_score(X_pca, labels_kmeans)

print("=== Métricas del modelo final ===")
print(f"  Coeficiente de Silueta:       {silh_final:.4f}")
print(f"  → Interpretación: ", end="")
if silh_final > 0.5:
    print("Excelente separación entre clusters")
elif silh_final > 0.3:
    print("Separación razonable (esperado en datos musicales con moods solapados)")
elif silh_final > 0.2:
    print("Separación débil — revisar K o features")
else:
    print("Clusters no bien definidos — revisar pipeline completo")

print(f"\n  Índice Davies-Bouldin:        {db_final:.4f} (menor = mejor, sin cota superior)")
print(f"  Índice Calinski-Harabasz:     {ch_final:.0f} (mayor = mejor, relativo al dataset)")

# Visualización de siluetas por cluster
from yellowbrick.cluster import SilhouetteVisualizer

fig, ax = plt.subplots(figsize=(10, 6))
visualizer = SilhouetteVisualizer(
    MiniBatchKMeans(n_clusters=K_OPTIMO, init='k-means++', n_init=10, random_state=42),
    colors='yellowbrick',
    ax=ax
)
visualizer.fit(X_pca)
visualizer.show()
```

---

## 9. Paso 8 — Interpretación semántica de los clusters

### 8.1 Perfil acústico de cada cluster (en variables originales)

```python
# IMPORTANTE: interpretar en el espacio ORIGINAL, no en el espacio PCA
# Los componentes PCA no tienen significado físico directo

variables_interpretacion = ['valence', 'energy', 'danceability', 'acousticness',
                             'instrumentalness', 'speechiness', 'liveness',
                             'loudness', 'tempo', 'popularity']

# Calcular medias por cluster
perfil_clusters = df_resultado.groupby('cluster')[variables_interpretacion].mean()

print("=== Perfil promedio por cluster (valores originales) ===")
print(perfil_clusters.round(3).to_string())
```

### 8.2 Radar chart para visualización del perfil

```python
from matplotlib.patches import FancyArrowPatch

# Variables para el radar (normalizar a [0,1] para comparabilidad visual)
variables_radar = ['valence', 'energy', 'danceability', 'acousticness',
                   'instrumentalness', 'speechiness', 'loudness', 'tempo']

# Normalizar para visualización
perfil_norm = perfil_clusters[variables_radar].copy()
for col in variables_radar:
    perfil_norm[col] = (perfil_norm[col] - perfil_norm[col].min()) / \
                        (perfil_norm[col].max() - perfil_norm[col].min() + 1e-8)

N = len(variables_radar)
angulos = [n / float(N) * 2 * np.pi for n in range(N)]
angulos += angulos[:1]

fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))
colores = plt.cm.Set2(np.linspace(0, 1, K_OPTIMO))

for i, (cluster_id, row) in enumerate(perfil_norm.iterrows()):
    valores = row.values.tolist()
    valores += valores[:1]
    ax.plot(angulos, valores, linewidth=2, linestyle='solid',
            label=f'Cluster {cluster_id}', color=colores[i])
    ax.fill(angulos, valores, alpha=0.15, color=colores[i])

ax.set_xticks(angulos[:-1])
ax.set_xticklabels(variables_radar, size=11)
ax.set_ylim(0, 1)
ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=10)
plt.title('Perfil acústico normalizado por cluster', size=14, y=1.08)
plt.tight_layout()
plt.show()
```

### 8.3 Posición en el plano de Russell (Valence–Energy)

```python
fig, ax = plt.subplots(figsize=(10, 8))

colores = plt.cm.Set2(np.linspace(0, 1, K_OPTIMO))

for i, (cluster_id, row) in enumerate(perfil_clusters.iterrows()):
    ax.scatter(row['valence'], row['energy'],
               s=300, color=colores[i], zorder=5,
               edgecolors='white', linewidths=2)
    ax.annotate(f'C{cluster_id}',
                xy=(row['valence'], row['energy']),
                xytext=(8, 8), textcoords='offset points',
                fontsize=12, fontweight='bold')

# Líneas divisorias del modelo de Russell
ax.axvline(x=0.5, color='gray', linestyle='--', alpha=0.5, linewidth=1)
ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, linewidth=1)

# Etiquetas de cuadrantes
ax.text(0.15, 0.85, 'Intenso / Agresivo', transform=ax.transAxes,
        fontsize=10, color='gray', alpha=0.7)
ax.text(0.65, 0.85, 'Alegre / Eufórico', transform=ax.transAxes,
        fontsize=10, color='gray', alpha=0.7)
ax.text(0.15, 0.10, 'Triste / Melancólico', transform=ax.transAxes,
        fontsize=10, color='gray', alpha=0.7)
ax.text(0.65, 0.10, 'Tranquilo / Relajante', transform=ax.transAxes,
        fontsize=10, color='gray', alpha=0.7)

ax.set_xlabel('Valence (positividad) →', fontsize=12)
ax.set_ylabel('Energy (intensidad) →', fontsize=12)
ax.set_title('Posición de clusters en el modelo de Russell', fontsize=14)
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.grid(True, alpha=0.2)
plt.tight_layout()
plt.show()
```

### 8.4 Validación cruzada con géneros musicales

```python
# track_genre se usa AQUÍ como validador externo, no entró al modelo
tabla_generos = pd.crosstab(df_resultado['cluster'], df_resultado['track_genre'])

print("=== Top 5 géneros por cluster ===")
for cluster_id in range(K_OPTIMO):
    top5 = tabla_generos.loc[cluster_id].nlargest(5)
    total_cluster = cluster_counts[cluster_id]
    print(f"\nCluster {cluster_id} ({total_cluster:,} canciones):")
    for genero, n in top5.items():
        pct = n / total_cluster * 100
        print(f"  {genero}: {n} ({pct:.1f}%)")

# Mapa de calor de pureza de género
top_generos_global = df_resultado['track_genre'].value_counts().head(20).index
tabla_reducida = tabla_generos[top_generos_global]
tabla_pct = tabla_reducida.div(tabla_reducida.sum(axis=1), axis=0) * 100

plt.figure(figsize=(18, 6))
sns.heatmap(tabla_pct, cmap='YlOrRd', annot=True, fmt='.0f',
            cbar_kws={'label': '% del cluster'})
plt.title('Distribución de top 20 géneros por cluster (%)')
plt.xlabel('Género musical')
plt.ylabel('Cluster')
plt.tight_layout()
plt.show()
```

### 8.5 Canciones representativas de cada cluster

```python
# Seleccionar canciones más cercanas al centroide de cada cluster
from sklearn.metrics.pairwise import euclidean_distances

print("=== Canciones representativas por cluster ===")
print("(Las 3 más cercanas al centroide en el espacio PCA)\n")

centroides_pca = kmeans_final.cluster_centers_
indices_modelo = df_model.index

for cluster_id in range(K_OPTIMO):
    mask = labels_kmeans == cluster_id
    puntos_cluster = X_pca[mask]
    centroide = centroides_pca[cluster_id].reshape(1, -1)
    distancias = euclidean_distances(puntos_cluster, centroide).flatten()
    idx_representativos = np.argsort(distancias)[:3]

    canciones_cluster = df_resultado[df_resultado['cluster'] == cluster_id]
    representativas = canciones_cluster.iloc[idx_representativos]

    print(f"Cluster {cluster_id}:")
    if 'artists' in representativas.columns and 'track_name' in df.columns:
        for _, row in representativas.iterrows():
            idx_original = row.name
            if idx_original in df.index:
                print(f"  - {df.loc[idx_original, 'artists']} — {df.loc[idx_original, 'track_name']}")
    print()
```

### 8.6 Proponer nombre semántico para cada cluster

```python
# Basarse en:
# 1. Posición en Valence-Energy (cuadrante de Russell)
# 2. Variables dominantes en el perfil
# 3. Géneros más frecuentes
# 4. Canciones representativas escuchadas manualmente

print("=== Propuesta de nombres semánticos ===")
print("Completar manualmente después de analizar los resultados anteriores:\n")

nombres_propuestos = {}  # Llenar después del análisis

for cluster_id in range(K_OPTIMO):
    v = perfil_clusters.loc[cluster_id, 'valence']
    e = perfil_clusters.loc[cluster_id, 'energy']
    a = perfil_clusters.loc[cluster_id, 'acousticness']
    ins = perfil_clusters.loc[cluster_id, 'instrumentalness']

    # Clasificación automática basada en Russell extendido
    if v > 0.5 and e > 0.5:
        mood = "Alegre / Energético"
    elif v < 0.5 and e > 0.5:
        mood = "Intenso / Agresivo"
    elif v > 0.5 and e < 0.5:
        mood = "Tranquilo / Positivo"
    else:
        mood = "Melancólico / Triste"

    modificador = ""
    if a > 0.5:
        modificador = " Acústico"
    elif ins > 0.3:
        modificador = " Instrumental"

    print(f"  Cluster {cluster_id}: {mood}{modificador}")
    print(f"    Valence={v:.2f}, Energy={e:.2f}, Acousticness={a:.2f}, Instrumentalness={ins:.2f}")
```

---

## 10. Paso 9 — Visualización final con UMAP

```python
# UMAP: proyección no lineal que preserva estructura local y global
# Superior a t-SNE para datasets grandes (86k canciones)
# Si los clusters forman "islas" separadas → modelo robusto

print("Calculando proyección UMAP (puede tardar 2-5 minutos)...")

reducer = umap.UMAP(
    n_components=2,
    n_neighbors=15,    # controla balance local/global
    min_dist=0.1,      # compresión de clusters (menor = más compacto)
    random_state=42,
    n_jobs=-1          # usar todos los núcleos disponibles
)

X_umap = reducer.fit_transform(X_pca)

# Visualización coloreada por cluster
fig, axes = plt.subplots(1, 2, figsize=(18, 7))
colores = plt.cm.Set2(np.linspace(0, 1, K_OPTIMO))

scatter = axes[0].scatter(X_umap[:, 0], X_umap[:, 1],
                           c=labels_kmeans, cmap='Set2',
                           alpha=0.4, s=3)
plt.colorbar(scatter, ax=axes[0], label='Cluster')
axes[0].set_title(f'UMAP coloreado por cluster (K={K_OPTIMO})', fontsize=12)
axes[0].set_xlabel('UMAP 1'); axes[0].set_ylabel('UMAP 2')

# Marcar centroides en el espacio UMAP
for cluster_id in range(K_OPTIMO):
    mask = labels_kmeans == cluster_id
    cx = X_umap[mask, 0].mean()
    cy = X_umap[mask, 1].mean()
    axes[0].scatter(cx, cy, s=200, color=colores[cluster_id],
                    edgecolors='black', linewidths=2, zorder=10)
    axes[0].text(cx + 0.3, cy + 0.3, f'C{cluster_id}', fontsize=10, fontweight='bold')

# Visualización coloreada por valence (para validar interpretación emocional)
scatter2 = axes[1].scatter(X_umap[:, 0], X_umap[:, 1],
                            c=df_resultado['valence'],
                            cmap='RdYlGn', alpha=0.4, s=3)
plt.colorbar(scatter2, ax=axes[1], label='Valence (0=triste, 1=alegre)')
axes[1].set_title('UMAP coloreado por Valence (validación)', fontsize=12)
axes[1].set_xlabel('UMAP 1'); axes[1].set_ylabel('UMAP 2')

plt.suptitle('Visualización UMAP del espacio acústico', fontsize=14)
plt.tight_layout()
plt.show()

print("\nInterpretación:")
print("  Si los clusters son 'islas' separadas → el modelo capturó estructura real")
print("  Si hay mucho solapamiento → considerar reducir K o revisar features")
```

---

## 11. Paso 10 — Modelo alternativo con GMM (opcional pero recomendado)

```python
# Gaussian Mixture Models: "soft clustering"
# Cada canción tiene probabilidad de pertenecer a cada cluster
# Más adecuado para moods que tienen bordes difusos

print("Seleccionando K óptimo para GMM usando BIC...")

bic_scores = []
aic_scores = []
k_range = range(K_MIN, K_MAX + 1)

for k in k_range:
    gmm = GaussianMixture(
        n_components=k,
        covariance_type='full',
        random_state=42,
        n_init=3,
        max_iter=200
    )
    gmm.fit(X_pca)
    bic_scores.append(gmm.bic(X_pca))
    aic_scores.append(gmm.aic(X_pca))
    print(f"  K={k}: BIC={bic_scores[-1]:.0f}, AIC={aic_scores[-1]:.0f}")

# Graficar BIC y AIC
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(list(k_range), bic_scores, 'bo-', label='BIC (criterio principal)', linewidth=2)
ax.plot(list(k_range), aic_scores, 'rs--', label='AIC', linewidth=2)
ax.set_xlabel('Número de componentes K')
ax.set_ylabel('Criterio de información (menor = mejor)')
ax.set_title('Selección de K para GMM')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# Entrenar GMM con K óptimo
K_GMM = list(k_range)[np.argmin(bic_scores)]
print(f"\nK óptimo para GMM según BIC: {K_GMM}")

gmm_final = GaussianMixture(
    n_components=K_GMM,
    covariance_type='full',
    random_state=42,
    n_init=5
)
gmm_final.fit(X_pca)

labels_gmm = gmm_final.predict(X_pca)
probs_gmm = gmm_final.predict_proba(X_pca)

# Identificar canciones "ambiguas" (pertenecen a dos moods)
entropia = -np.sum(probs_gmm * np.log(probs_gmm + 1e-10), axis=1)
df_resultado['entropia_gmm'] = entropia
df_resultado['cluster_gmm'] = labels_gmm

print(f"\nCanciones con alta ambigüedad emocional (entropía > 0.7):")
print(f"  {(entropia > 0.7).sum():,} canciones ({(entropia > 0.7).mean()*100:.1f}%)")
print("Estas canciones mezclan dos estados de ánimo — información valiosa para el informe")

# Comparar K-Means vs GMM
print(f"\n=== Comparación K-Means vs GMM ===")
print(f"K-Means (K={K_OPTIMO}): Silhouette = {silh_final:.3f}")
silh_gmm = silhouette_score(X_pca, labels_gmm, sample_size=10000, random_state=42)
print(f"GMM     (K={K_GMM}): Silhouette = {silh_gmm:.3f}")
print(f"Usar ambos modelos y reportar cuál captura mejor la estructura emocional")
```

---

## 12. Checklist final antes de entregar

### Preprocesamiento

- [ ] `duration_ms` excluida de `df_model`
- [ ] `popularity` excluida de `df_model`
- [ ] `track_genre` excluida de `df_model` (guardada para validación)
- [ ] Análisis de distribución de géneros realizado
- [ ] Transformación logarítmica aplicada a `instrumentalness`, `speechiness`, `liveness`
- [ ] Circular Encoding aplicado a `key` y `time_signature`
- [ ] `mode` convertida a binario (0/1)
- [ ] `StandardScaler` aplicado sobre `df_model` FINAL (no sobre df intermedio)
- [ ] Análisis de asimetría (skewness) reportado con valores numéricos
- [ ] Análisis VIF de multicolinealidad reportado

### PCA

- [ ] Scree Plot generado y analizado
- [ ] Criterio de selección de `n_components` documentado (90% varianza recomendado)
- [ ] Loadings interpretados y nombrados los componentes
- [ ] Varianza explicada reportada por componente

### Clustering

- [ ] `random_state=42` en todas las instancias de modelos
- [ ] Métricas evaluadas para K=3 a K=12 (mínimo)
- [ ] Método del codo + Silhouette + Davies-Bouldin usados conjuntamente
- [ ] K elegido con justificación que incluya criterio cuantitativo Y cualitativo
- [ ] Distribución de canciones por cluster verificada (ningún cluster < 5%)

### Interpretación y validación

- [ ] Perfil de medias originales calculado por cluster
- [ ] Radar chart generado
- [ ] Posición en plano Valence-Energy graficada
- [ ] Tabla de contingencia cluster vs género generada
- [ ] Top 5 géneros por cluster reportados
- [ ] 3 canciones representativas por cluster identificadas
- [ ] Nombre semántico propuesto para cada cluster

### Visualización

- [ ] Visualización UMAP generada
- [ ] UMAP coloreado por cluster Y por valence
- [ ] Comparación K-Means vs GMM (si se implementó)

### Informe

- [ ] Limitaciones del dataset (desbalance de géneros) documentadas
- [ ] Justificación de exclusión de `duration_ms` y `popularity`
- [ ] Justificación de `StandardScaler` sobre `MinMaxScaler`
- [ ] Valor de varianza retenida por PCA reportado
- [ ] Métricas de validación reportadas con interpretación

---

## 13. Resumen de decisiones metodológicas para el informe

Esta sección resume las decisiones técnicas y su justificación académica, lista para incluir en el informe.

### Variables incluidas y excluidas del modelo

| Variable | Decisión | Justificación |
|---|---|---|
| `danceability` | Incluida | Característica acústica directa de mood |
| `energy` | Incluida | Eje principal del modelo de Russell |
| `valence` | Incluida | Eje principal del modelo de Russell |
| `loudness` | Incluida (estandarizada) | Correlacionada con energy pero no redundante tras PCA |
| `tempo` | Incluida (estandarizada) | Influye en percepción emocional |
| `acousticness` | Incluida | Diferencia música acústica de electrónica |
| `instrumentalness` | Incluida (log) | Diferencia música vocal de instrumental |
| `speechiness` | Incluida (log) | Diferencia géneros hablados (hip-hop, rap) |
| `liveness` | Incluida (log) | Diferencia grabaciones en vivo |
| `key` | Incluida (Circular) | Información armónica con codificación cíclica |
| `time_signature` | Incluida (Circular) | Información rítmica con codificación cíclica |
| `mode` | Incluida (binaria) | Mayor vs menor tiene connotaciones emocionales |
| `duration_ms` | **Excluida** | No define el mood de una canción |
| `popularity` | **Excluida** | Variable de mercado, no acústica |
| `track_genre` | **Excluida del modelo** (usada para validación) | Etiqueta externa de validación |

### Decisiones de escalado

Se empleó `StandardScaler` en lugar de `MinMaxScaler` porque el dataset contiene variables con distribuciones asimétricas y con outliers residuales. MinMaxScaler comprime todos los valores cuando existe un outlier extremo, reduciendo la capacidad discriminatoria del algoritmo. StandardScaler centra cada variable en media=0 y std=1, siendo menos sensible a valores extremos y más adecuado para algoritmos basados en distancia euclidiana como K-Means, así como para PCA que opera sobre la matriz de covarianza.

### Uso de PCA

Se aplicó PCA después del escalado para: (1) eliminar redundancia entre variables correlacionadas (`energy`–`loudness` con r≈0.75, `acousticness`–`energy` con r≈-0.74), evitando que el algoritmo cuente dos veces la misma información; (2) reducir el ruido en dimensiones de baja varianza; y (3) mejorar la eficiencia computacional. El número de componentes se determinó mediante el criterio de varianza acumulada (umbral del 90%).

### Elección del algoritmo

Se empleó `MiniBatchKMeans` como algoritmo principal por su eficiencia con 86,467 registros. La selección de K se realizó mediante la convergencia de tres métricas: coeficiente de silueta, índice Davies-Bouldin, e índice Calinski-Harabasz. Se implementó adicionalmente un modelo GMM para capturar la naturaleza probabilística de los estados de ánimo musicales, cuya interpretación basada en entropía permite identificar canciones con perfiles emocionales híbridos.

### Interpretación semántica

Los clusters se interpretaron mediante el modelo de Russell (1980) proyectando los centroides en el plano Valence-Energy, complementado con el perfil de medias de todas las variables originales y validado externamente mediante la distribución de `track_genre` en cada cluster, la cual no participó en el entrenamiento.

---

*Documento generado el 10 de abril de 2026 — Proyecto Minería de Datos 2026-1*
