# Modelo Predictivo de Clasificación de Pistas de Música de Spotify


El presente proyecto tiene como objetivo aplicar técnicas de **minería
de datos** sobre un conjunto de datos de pistas musicales provenientes
de Spotify. A partir de las características acústicas de cada canción,
se busca analizar patrones en los datos y desarrollar modelos que
permitan comprender mejor la estructura musical de los géneros.

El dataset utilizado contiene información de miles de canciones
distribuidas en **más de 100 géneros musicales**, junto con variables
numéricas que describen propiedades acústicas como energía, ritmo,
intensidad y positividad de la canción.

Este proyecto busca aplicar el **proceso de descubrimiento de
conocimiento en bases de datos (KDD)**, siguiendo una metodología
estructurada que incluya:

-   Comprensión de los datos
-   Limpieza y preprocesamiento
-   Exploración estadística
-   Identificación de patrones
-   Construcción de modelos predictivos
-   Interpretación de resultados

El análisis se desarrollará utilizando **Python y Google Colab**, con
bibliotecas especializadas en análisis de datos y aprendizaje
automático. Con el apoyo de Curson con las siguientes extensiones:
Jupyter → editar notebooks .ipynb directamente
Python (Microsoft) → linting, autocompletado
csv → previsualizar el dataset
---

## 1. Objetivo General

Desarrollar un modelo de clasificación supervisada capaz de predecir el género musical de una canción a partir de sus características acústicas, utilizando técnicas de minería de datos sobre un dataset de pistas de Spotify. El proyecto contempla además un análisis de agrupamiento no supervisado que permita descubrir estructuras latentes en los datos, independientes de las etiquetas de género predefinidas.

## 2. Objetivos Específicos

- Realizar un análisis exploratorio de datos (EDA) profundo para identificar patrones, distribuciones y diferencias estadísticas entre géneros musicales según sus atributos acústicos.
- Entrenar y evaluar distintos modelos de clasificación multiclase para determinar el algoritmo con mejor desempeño predictivo sobre la variable `track_genre`.
- Aplicar técnicas de agrupamiento no supervisado para descubrir clusters naturales de canciones y contrastarlos con las etiquetas de género originales.
- Analizar la importancia de las variables para identificar qué características acústicas son más relevantes en la diferenciación de géneros musicales.

---

## 3. Descripción del Dataset

**Nombre:** Spotify Tracks Dataset  
**Fuente:** Kaggle  
**Formato:** CSV  
**Tamaño:** 20.12 MB  
**Licencia:** Open Database / © Original Authors  

El dataset contiene pistas de Spotify distribuidas en **125 géneros musicales distintos**. Cada fila representa una canción única y está descrita por un conjunto de metadatos y características acústicas calculadas por los algoritmos de Spotify.

### 3.1 Estructura del Dataset

El archivo `dataset.csv` contiene **21 columnas** organizadas en tres categorías:

#### Identificadores y Metadatos

| Columna | Tipo | Descripción |
|---|---|---|
| `track_id` | `str` | ID único de la pista en Spotify. Puede aparecer más de una vez si la canción pertenece a múltiples álbumes o géneros. |
| `artists` | `str` | Nombre(s) del artista o artistas. Cuando hay varios, están separados por `;`. |
| `album_name` | `str` | Nombre del álbum en el que aparece la pista. |
| `track_name` | `str` | Nombre de la canción. |
| `explicit` | `bool` | Indica si la pista tiene contenido explícito (`true`) o no (`false`). |

#### Variables de Popularidad y Duración

| Columna | Tipo | Rango | Descripción |
|---|---|---|---|
| `popularity` | `int` | 0 – 100 | Índice de popularidad calculado por Spotify basado en reproducciones recientes. 100 es la máxima popularidad. Canciones duplicadas (single vs álbum) se puntúan de forma independiente. |
| `duration_ms` | `int` | ~104K – 5.24M ms | Duración de la pista en milisegundos. La mayoría de canciones se concentra entre 104,000 ms (≈1.7 min) y 314,000 ms (≈5.2 min). Hay outliers con duraciones extremas. |

#### Características Acústicas (Features de Modelado)

Estas son las variables principales para los modelos. Todas son calculadas por Spotify a partir del audio de la pista:

| Columna | Tipo | Rango | Descripción |
|---|---|---|---|
| `danceability` | `float` | 0.0 – 1.0 | Qué tan adecuada es la canción para bailar. Combina tempo, estabilidad rítmica, fuerza del beat y regularidad general. |
| `energy` | `float` | 0.0 – 1.0 | Medida perceptual de intensidad y actividad. Canciones energéticas suenan rápido, fuerte y ruidoso (ej. death metal = alta energía; preludio de Bach = baja energía). |
| `key` | `int` | -1 – 11 | Tonalidad de la canción usando notación Pitch Class (0=C, 1=C♯/D♭, 2=D… 11=B). El valor -1 indica que no se detectó tonalidad. |
| `loudness` | `float` | aprox. -60 – 0 dB | Volumen general de la pista en decibeles (dB). Es el promedio de toda la canción. **Importante:** está en una escala distinta al resto de variables, lo que requiere normalización.  |
| `mode` | `int` | 0 o 1 | Modalidad de la canción: mayor (1) o menor (0). |
| `speechiness` | `float` | 0.0 – 1.0 | Presencia de palabras habladas. >0.66: probable todo hablado (podcast, audiolibro). 0.33–0.66: mezcla de música y habla (rap). <0.33: música instrumental o con letra cantada. |
| `acousticness` | `float` | 0.0 – 1.0 | Confianza en que la pista es acústica (sin amplificación electrónica). 1.0 = alta certeza de que es acústica. |
| `instrumentalness` | `float` | 0.0 – 1.0 | Predicción de ausencia de voz humana. Valores cercanos a 1.0 indican que la canción es probablemente instrumental. Los sonidos "ooh/aah" cuentan como instrumentales. |
| `liveness` | `float` | 0.0 – 1.0 | Detecta presencia de audiencia en la grabación. Valores >0.8 indican alta probabilidad de ser una grabación en vivo. |
| `valence` | `float` | 0.0 – 1.0 | "Positividad" musical transmitida. Alto valence = alegre, eufórico. Bajo valence = triste, deprimido, enojado. |
| `tempo` | `float` | aprox. 0 – 250 BPM | Tempo estimado en pulsaciones por minuto (BPM). También requiere normalización respecto a otras features. |
| `time_signature` | `int` | 3 – 7 | Compás estimado de la canción (3=3/4, 4=4/4… 7=7/4). |

#### Variable Objetivo

| Columna | Tipo | Descripción |
|---|---|---|
| `track_genre` | `str` | Género musical al que pertenece la pista. Hay **125 géneros distintos** en el dataset. Esta es la variable a predecir en el Modelo 1 y el punto de comparación en el Modelo 2. |

### 3.2 Observaciones Importantes sobre el Dataset

- El dataset tiene **~114,000 filas**, con exactamente **2,280 canciones por género**, lo que lo hace inicialmente balanceado a nivel de etiquetas.
- Sin embargo, el `track_id` no es único por fila: una misma canción puede aparecer en múltiples géneros, lo que introduce duplicados que deben gestionarse en el preprocesamiento.
- La variable `popularity` presenta una distribución sesgada: muchas canciones tienen popularidad 0 (canciones antiguas o de nicho que ya no se reproducen).
- `loudness` y `tempo` tienen escalas numéricas completamente distintas al resto de features (que están en 0–1), lo que hace que la normalización sea imprescindible para algoritmos sensibles a la escala.
- Algunos géneros son semánticamente muy cercanos (ej. `rock` y `alt-rock`, `pop` y `indie-pop`), lo que generará confusión natural entre clases que es interesante analizar.

---

## 4. Contexto del Temario — Minería de Datos 2026-1

El proyecto está diseñado para cubrir los principales bloques temáticos del curso a lo largo del semestre:

| Bloque | Temas | Cuándo se aplica |
|---|---|---|
| **Fundamentos** | Tipos de datos, preprocesamiento, normalización, manejo de nulos y duplicados | Etapa 1 |
| **EDA y Estadística** | Distribuciones, correlaciones, estadísticos descriptivos, visualización | Etapa 1 |
| **Clasificación Supervisada** | Árboles de Decisión, Naive Bayes, KNN | Etapa 2 (Modelo 1) |
| **Evaluación de Modelos** | Matrices de confusión, precisión, recall, F1-score, validación cruzada | Etapa 2 (Modelo 1) |
| **Importancia de Variables** | Selección de características, feature importance | Etapa 2 (Modelo 1) |
| **Agrupamiento** | K-means, algoritmos jerárquicos, métricas de distancia y similitud | Etapa 3 (Modelo 2) — a partir del 23 de marzo |
| **Evaluación de Clusters** | Coeficiente de silueta, índice de Davies-Bouldin, inercia | Etapa 3 (Modelo 2) |
| **Análisis e Interpretación** | Comparación de resultados, conclusiones, presentación | Etapa 4 |

---

## 5. Estructura del Proyecto por Etapas

---

### ETAPA 1 — Preprocesamiento, EDA y Preparación del Dataset

> **Objetivo:** Conocer profundamente los datos, limpiarlos y dejarlos en condiciones óptimas para el modelado.

Esta etapa es la base de todo el proyecto. Un análisis exploratorio riguroso no solo garantiza que los modelos funcionen correctamente, sino que también permite descubrir patrones e hipótesis sobre los géneros que enriquecen las conclusiones finales.

#### 1.1 Limpieza de Datos

Se deben identificar y resolver todos los problemas estructurales del dataset antes de cualquier análisis:

- **Valores nulos:** Revisar si existen celdas vacías en las columnas de features acústicas o en `track_genre`. Decidir si imputar (media, mediana) o eliminar esas filas según la magnitud del problema.
- **Duplicados:** Dado que una misma canción puede aparecer en múltiples géneros, es necesario definir una estrategia clara: ¿se eliminan los duplicados de `track_id` o se conservan porque aportan información de múltiples etiquetas? Esta decisión tiene impacto directo en el modelado.
- **Inconsistencias:** Revisar que los valores de variables categóricas (`key`, `mode`, `time_signature`) estén dentro de sus rangos válidos. Verificar que `explicit` sea efectivamente booleano.
- **Outliers:** Identificar canciones con duraciones extremas o features fuera de rango que puedan distorsionar los modelos.

#### 1.2 EDA Profundo

El análisis exploratorio debe responder preguntas concretas sobre el dataset:

- **Distribuciones univariadas:** ¿Cómo se distribuye cada feature acústica a nivel global? ¿Hay sesgo o distribuciones bimodales? Se aplica a todas las variables numéricas.
- **Análisis por género:** Para cada género, calcular la media y desviación estándar de cada feature. El objetivo es visualizar si los géneros tienen "firmas acústicas" distintas.
- **Correlaciones entre features:** Construir una matriz de correlación para identificar qué variables se mueven juntas (ej. ¿`energy` y `loudness` están correlacionadas?). Features muy correlacionadas pueden ser redundantes.
- **Relación con popularidad:** Explorar si existe algún patrón acústico que se asocie con canciones más populares.
- **Distribución de géneros:** Confirmar el balance de clases. Evaluar si la variable objetivo está realmente balanceada o si existen subgéneros que conviene revisar.

#### 1.3 Reducción de Géneros (si es necesario)

Con 125 géneros, el problema de clasificación es muy ambicioso y potencialmente ruidoso. Se debe evaluar si trabajar con todos los géneros es viable o conveniente:

- Identificar géneros que comparten características acústicas muy similares (ej. `pop`, `indie-pop`, `k-pop`) y valorar si agruparlos en una categoría más amplia.
- Evaluar si algunos géneros tienen tan pocas canciones distintivas que el clasificador no puede aprender de ellos de forma confiable.
- La decisión de reducir o no debe estar justificada con evidencia del EDA, no arbitrariamente. Si se reduce, documentar el criterio de agrupación.

#### 1.4 Visualización Clara

Las visualizaciones de esta etapa deben ser comunicables, no solo exploratorias. Se espera producir:

- **Heatmap de correlación** entre todas las features acústicas.
- **Boxplots o violinplots** de las features más relevantes segmentados por género (al menos para un subconjunto representativo de géneros).
- **Radar charts o parallel coordinates** para comparar el "perfil acústico" promedio de géneros seleccionados.
- **Distribuciones de popularidad** y su relación con géneros o features.
- Cualquier visualización que ayude a justificar las decisiones tomadas en la reducción de géneros o el manejo de outliers.

---

### ETAPA 2 — Modelo 1: Clasificación Supervisada de Géneros

> **Objetivo:** Predecir el género musical (`track_genre`) a partir de las características acústicas, comparando el desempeño de distintos algoritmos de clasificación.

Esta es la etapa central del proyecto y la que más temas del curso integra directamente.

#### 2.1 Preparación para el Modelado

Con los datos ya limpios del Etapa 1, se finaliza la preparación para los clasificadores: normalización o estandarización de features con escalas distintas (`loudness`, `tempo`), codificación de variables categóricas si aplica, y definición del conjunto de features de entrada vs. la variable objetivo.

#### 2.2 División del Dataset

Separación del dataset en conjuntos de entrenamiento y prueba (ej. 80/20 o con validación cruzada estratificada para respetar el balance de clases).

#### 2.3 Entrenamiento de Clasificadores

Se entrenarán y compararán al menos los tres modelos vistos en el curso:

- **Árbol de Decisión:** Permite interpretar directamente qué features y umbrales el modelo usa para clasificar. Facilita la comprensión de la lógica de clasificación.
- **Naive Bayes:** Asume independencia entre features. Rápido y como línea base sólida. Interesante para analizar su comportamiento cuando las features están correlacionadas.
- **K-Nearest Neighbors (KNN):** Clasifica basándose en similitud. Sensible a la escala (por eso la normalización es crítica) y al valor de K, que se debe tunear.

#### 2.4 Evaluación y Comparación

Para cada modelo se calcula el conjunto estándar de métricas de evaluación multiclase: exactitud global, precisión, recall y F1-score por clase. La **matriz de confusión** es la herramienta clave: permite identificar qué pares de géneros se confunden sistemáticamente entre sí (ej. Metal vs. Rock, Pop vs. Dance-Pop), lo cual es en sí mismo un resultado analítico interesante.

#### 2.5 Importancia de Variables

Analizar qué features contribuyen más al poder predictivo del modelo ganador. En el caso del Árbol de Decisión esto es directo a través del `feature_importance`. Para KNN se pueden usar técnicas de perturbación. El objetivo es poder afirmar con evidencia cuáles características acústicas diferencian mejor los géneros.

---

### ETAPA 3 — Modelo 2: Agrupamiento No Supervisado

> **Objetivo:** Descubrir agrupaciones naturales en las canciones sin usar las etiquetas de género, y contrastar esos clusters con los géneros reales.

Esta etapa se desarrolla a partir del 23 de marzo, en paralelo con los temas de agrupamiento del curso.

#### 3.1 Preparación para Clustering

El clustering es especialmente sensible a la escala y a las variables irrelevantes. Se revisarán las decisiones de normalización y se evaluará si conviene reducir dimensionalidad (por ejemplo, con PCA) antes de aplicar los algoritmos, especialmente dado el alto número de features.

#### 3.2 K-means

Aplicación del algoritmo K-means con distintos valores de K. Uso del **método del codo** (inercia vs. K) y el **coeficiente de silueta** para determinar el número óptimo de clusters. El análisis buscará responder si las canciones se agrupan de forma coherente con los géneros predefinidos o si emergen agrupaciones distintas con significado propio (ej. "música enérgica bailable", "música acústica tranquila").

#### 3.3 Clustering Jerárquico

Aplicación de agrupamiento aglomerativo con diferentes métricas de distancia y criterios de enlace. El **dendrograma** resultante permitirá visualizar la estructura jerárquica de similitud entre géneros o grupos de canciones.

#### 3.4 Interpretación y Contraste

Comparar los clusters obtenidos con las etiquetas reales de `track_genre`. Describir el "perfil acústico" de cada cluster (qué valores promedio tienen sus features) y asignarles una interpretación semántica. Evaluar en qué medida los algoritmos de clustering "redescubren" los géneros originales.

---

### ETAPA 4 — Análisis Integrado y Conclusiones

> **Objetivo:** Sintetizar los resultados de ambos modelos, extraer conclusiones y preparar la presentación final.

#### 4.1 Análisis Comparativo

Poner en diálogo los resultados del Modelo 1 y el Modelo 2. ¿Los géneros que el clasificador confunde son los mismos que el clustering agrupa juntos? ¿Las features más importantes para la clasificación son también las que mejor separan los clusters?

#### 4.2 Conclusiones del Proyecto

Responder a la pregunta central: *¿Las características acústicas de una canción son suficientes para predecir su género musical?* Reflexionar sobre las limitaciones del enfoque (géneros como construcciones culturales que pueden no estar capturadas puramente por atributos acústicos) y sobre qué haría falta para mejorar los modelos.

#### 4.3 Entregables Finales

- Notebook(s) de Colab documentados y reproducibles con todo el pipeline.
- Informe escrito con metodología, resultados y conclusiones.
- Presentación para la clase con los hallazgos más relevantes.

---

## 6. Resumen Visual del Pipeline

```
Dataset Spotify (114K canciones, 125 géneros, 21 columnas)
        │
        ▼
┌─────────────────────────────────────────────┐
│  ETAPA 1 — Preprocesamiento y EDA           │
│  Limpieza → EDA profundo → Reducción        │
│  de géneros (si aplica) → Visualización     │
└─────────────────────────────────────────────┘
        │
        ▼
┌──────────────────────────┐   ┌──────────────────────────────┐
│  ETAPA 2 — Modelo 1      │   │  ETAPA 3 — Modelo 2          │
│  Clasificación Supervisada│   │  Clustering No Supervisado   │
│  Árbol | Naive Bayes | KNN│   │  K-means | Jerárquico        │
└──────────────────────────┘   └──────────────────────────────┘
        │                               │
        └───────────────┬───────────────┘
                        ▼
        ┌───────────────────────────────┐
        │  ETAPA 4 — Análisis Integrado │
        │  Comparación · Conclusiones   │
        │  Informe · Presentación       │
        └───────────────────────────────┘
```

---

*Documento de contexto del proyecto — Minería de Datos 2026-1 — Universidad Nacional de Colombia*
