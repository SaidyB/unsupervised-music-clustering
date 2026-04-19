

Análisis técnico y prospectivo de la
segmentación de canciones mediante
algoritmos de agrupamiento no
supervisado aplicados a características
acústicas
La segmentación de canciones basada en descriptores de audio es un campo fundamental
dentro del Music Information Retrieval (MIR) que busca trascender las limitaciones de los
metadatos tradicionales. El presente reporte técnico evalúa exhaustivamente el pipeline de
preprocesamiento, análisis exploratorio de datos (EDA) y modelado propuesto para un
conjunto de datos de aproximadamente 114,000 canciones de Spotify, con el objetivo de
establecer grupos con significado emocional o estilístico mediante técnicas de clustering no
supervisado.
## 1
A través de un análisis comparativo con proyectos exitosos y literatura
académica, se establecen recomendaciones críticas para optimizar la identificación de estados
de ánimo y perfiles musicales.
Análisis de proyectos y modelos exitosos de
referencia
La literatura académica y la práctica en la industria han consolidado marcos de trabajo
robustos para la clasificación de música por estados de ánimo. La efectividad de estos
modelos radica en la capacidad de transformar medidas físicas y perceptuales del audio en
dimensiones psicológicas coherentes.
Investigaciones académicas en Music Information Retrieval (MIR)
Un estudio de referencia fundamental es el análisis de subgrupos de música de baile realizado
por un equipo de investigación en 2022.
## 3
En este proyecto, se extrajeron características de
audio mediante la API de Spotify para 278 canciones identificadas por usuarios como "música
para moverse". Los investigadores aplicaron el algoritmo K-means sobre datos estandarizados,
lo que permitió identificar cinco subgrupos con perfiles acústicos y funcionales claramente
diferenciados. Este proyecto destaca por su validación externa, comparando los clusters
obtenidos con un dataset base de 3.7 millones de pistas, lo que confirmó que la música de baile
posee niveles significativamente más altos de energía, bailabilidad y sonoridad, junto con una
menor acusticidad e instrumentalidad en comparación con el promedio general de la música.
## 3

## Cluster Identificado Características
## Dominantes
## Interpretación
## Semántica
## Géneros Asociados
Happy-Energy Alta valencia,
bailabilidad y
sonoridad
Alegre, eufórico,
festivo
## Pop, Funk, Soul
Sad-Energy Alta energía y
sonoridad, baja
valencia
Intenso, agresivo,
cargado
## Metal, Rock, House
Sad-Instrumental Alta
instrumentalidad,
baja popularidad
## Melancólico,
contemplativo
## Trance, Techno
## Atmosférico
Fast-Lyrical Alta presencia de
palabra hablada,
tempo rápido
Rítmico, verbalmente
denso
## Hip-hop, Rap
Soft-Acoustic Alta acusticidad, baja
sonoridad y energía
Calmado, relajante,
íntimo
## Jazz, Soul, Folk
## 3
Otro estudio crítico presentado en la conferencia ISMIR 2018 por Zangerle et al. exploró la
representación de preferencias musicales mediante descriptores de contenido.
## 4
Este trabajo
es particularmente relevante porque comparó el rendimiento del clustering tradicional
(K-means) frente a modelos probabilísticos basados en Gaussian Mixture Models (GMM). Los
resultados demostraron que la representación de los usuarios a través de densidades
probabilísticas en lugar de asignaciones rígidas de clusters permitía una recomendación de
música más precisa, capturando la naturaleza multifacética del comportamiento humano.
## 4
## El
éxito de este modelo radicó en el uso de la métrica de desviación absoluta de la mediana
(MAD) para filtrar anomalías y la aplicación de proyecciones UMAP para reducir la

dimensionalidad de forma que se preservaran las relaciones de proximidad local.
## 4
Casos de estudio en entornos de ciencia de datos aplicada
En el ámbito de la investigación aplicada disponible en repositorios como Kaggle y Medium, el
proyecto de Roman Lakner (2025) proporciona una hoja de ruta técnica similar al contexto del
equipo.
## 6
Lakner utilizó un dataset de 114,000 canciones distribuidas en 125 géneros. Su
enfoque se basó en el uso de StandardScaler para balancear variables con escalas dispares y el
método del codo para determinar que  era el número óptimo de agrupaciones.
## 6
## Los
clusters resultantes lograron separar con éxito música para entrenamiento (alta energía, tempo
rápido) de baladas suaves (alta acusticidad, tempo lento) y piezas experimentales
instrumentales.
## 6
Por otro lado, el proyecto "Spotimoji" demuestra el uso de clustering para predecir estados de
ánimo y asignar etiquetas visuales (emojis).
## 7
Este enfoque fue exitoso porque integró el análisis
de componentes principales (PCA) antes del clustering para eliminar la redundancia entre
características altamente correlacionadas, permitiendo que el algoritmo K-means operara en
un espacio latente donde las distancias eran más representativas del contenido emocional.
## 7

Asimismo, el proyecto de Avesh Srivastava (2025) mostró que el uso de solo 5 componentes de
PCA permite explicar más del 80% de la varianza total del dataset de Spotify, simplificando
drásticamente el modelo sin perder información crítica sobre la estructura de los datos.
## 8

Referencia Técnica Principal Tamaño del
## Dataset
## Hallazgo Clave
## PMC 2022
(Mood/Dance)
K-means, ANOVA 278 (identificados) Identificó 5
dimensiones de
música funcional.
## 3
## ISMIR 2018
(Zangerle)
GMM, K-means,
## UMAP
8M tracks / 13k
usuarios
## Modelos
probabilísticos
superan a los
binarios.
## 4
## Roman Lakner
## (2025)
## K-means,
StandardScaler
114k tracks Siete clusters
definen estilos de
vida (Hype, Chill,
etc.).
## 6
Srivastava (2025) PCA + K-means Spotify Audio
## Features
5 componentes
explican el 80% de

la varianza.
## 8
MoodyLyrics
## 9
## Deep Neural
## Networks
2,595 canciones Validación de
cuadrantes de
Russell con letras.
## 9
## 3
Evaluación crítica del preprocesamiento y EDA ya
realizados
El análisis del material documentado por el equipo revela una base sólida pero con omisiones
técnicas que podrían comprometer la integridad de los resultados del clustering,
especialmente debido a la sensibilidad de los algoritmos de agrupación a la escala y
distribución de los datos.
Evaluación de las decisiones de limpieza
La eliminación de duplicados basada en track_id es una medida fundamental y correcta.
## 1
En los
conjuntos de datos de Spotify, una pista a menudo se etiqueta bajo múltiples géneros debido a
la estructura de las listas de reproducción. Mantener estas réplicas sesgaría el clustering,
inflando artificialmente la densidad de ciertas regiones del espacio acústico.
## 1
En cuanto al tratamiento de valores nulos, el código actual identifica la falta de un registro en
artists, album_name y track_name.
## 1
Aunque la incidencia es mínima, es una práctica
recomendada en MIR eliminar estas filas o imputarlas formalmente, ya que la ausencia de
metadatos dificulta la etapa de validación semántica de los clusters.
## 10
Respecto a los filtros de outliers:
## 1.
Duración (duration_ms): El filtro que conserva pistas entre 1 y 8 minutos es
técnicamente acertado para un análisis de estados de ánimo musicales.
## 1
Las pistas de
menos de 60 segundos suelen ser introducciones o efectos de sonido, mientras que las
de más de 8 minutos suelen ser mezclas de DJ o grabaciones de conciertos, las cuales
poseen perfiles acústicos heterogéneos que actúan como ruido para el algoritmo.
## 6
## 2.
Sonoridad (loudness): El equipo eliminó 67 valores superiores a 0 dB.
## 1
## Aunque
teóricamente la escala de Spotify es negativa, este paso debe realizarse con precaución.
En el mastering digital moderno, pueden ocurrir picos inter-sample sobre 0 dB. Sin
embargo, en términos de minería de datos, estos valores suelen ser errores de
codificación o artefactos que pueden distorsionar las métricas de distancia, por lo que su
eliminación es aceptable.
## 10
## 3.
Habla (speechiness): Se observó un filtro preliminar para eliminar valores altos de
speechiness (> 0.9).
## 1
Esta es una decisión crucial, ya que el objetivo es segmentar música.
Valores cercanos a 1.0 identifican podcasts, audiolibros o poesía, cuyo perfil acústico es

radicalmente distinto al musical.
## 1
Mapeo de variables categóricas: El problema de la topología musical
El mapeo realizado de las variables key, mode y time_signature a formato de texto (string) es
útil para la interpretación humana pero altamente problemático para el clustering.
## 1
## Los
algoritmos como K-means requieren entradas numéricas continuas y operan bajo el supuesto
de que los valores cercanos están relacionados.
## ●
Key (Tonalidad): Al convertir la clave musical en una categoría (C, C#, D), se pierde la
información de proximidad armónica. Sin embargo, dejarla como enteros (0-11) también
es erróneo, ya que el algoritmo trataría la clave 11 como "muy lejana" de la clave 0,
cuando en el círculo cromático son adyacentes.
## 13
## ●
Recomendación: Se recomienda aplicar Circular Encoding (codificación cíclica)
utilizando transformaciones de seno y coseno.
## 13
Esto proyecta la clave musical en un
círculo unitario, preservando la relación de que la clave 11 (B) está físicamente cerca de la
clave 0 (C).
## 14


Esta técnica debe aplicarse también a time_signature para capturar la periodicidad rítmica de
forma que las distancias matemáticas reflejen similitudes estructurales reales.
## 13
Evaluación de la normalización: MinMaxScaler vs. StandardScaler
El equipo aplicó MinMaxScaler a loudness, tempo y popularity.
## 1
Esta técnica escala los datos al
rango . Si bien esto parece coherente con otras variables originales de Spotify (como energy o
valence), el uso de MinMaxScaler en presencia de outliers es un riesgo metodológico
significativo.
## 16
La evidencia sugiere que para modelos basados en varianza como PCA y clustering por
distancias, el StandardScaler (Z-score normalization) es generalmente superior.
## 16

StandardScaler centra los datos en una media de 0 y una desviación estándar de 1, lo cual es
menos susceptible a la compresión de datos causada por un valor extremo.
## 17
Por ejemplo, una
canción con un tempo anómalo de 240 BPM "aplastaría" el resto de la distribución del tempo
entre 0 y 0.4 si se usa MinMaxScaler, reduciendo la capacidad del algoritmo para distinguir
entre canciones de 90 BPM y 110 BPM.
## 17


## Atributo Distribución
## Observada
## Recomendación
de Escalado
## Razón Técnica
## Tempo Aproximadamente
## Normal
StandardScaler Minimiza el impacto
de ritmos
extremos.
## 16
Loudness Sesgada a la
izquierda
RobustScaler /
StandardScaler
Maneja la asimetría
de la sonoridad.
## 17
## Popularity Multimodal /
## Sesgada
StandardScaler Preserva la
distribución
relativa.
## 20
Instrumentalness Alta asimetría
(Larga cola)
## Transformación
## Logarítmica
Reduce el sesgo de
valores cercanos a
## 0.
## 10
## 10
Profundidad del EDA y análisis de redundancia
El análisis exploratorio realizado es descriptivo pero carece de un estudio de multicolinealidad
formal.
## 1
El reporte menciona correlaciones altas (0.75 entre energía y sonoridad, -0.74 entre
acusticidad y energía).
## 1
En el clustering, si dos variables están fuertemente correlacionadas, el
algoritmo cuenta dos veces la misma "información", lo que distorsiona el cálculo de la distancia
euclidiana hacia esa dimensión específica.
## 21
Falta también un análisis de asimetría (skewness). Variables como instrumentalness,
speechiness y liveness presentan concentraciones masivas cerca del valor 0.
## 10
Sin una
transformación previa (como raíz cuadrada o logaritmo), estas variables aportarán poca
información discriminatoria al clustering, ya que la mayoría de los puntos de datos estarán
agrupados en un rincón del hiperespacio.
## 10
Evaluación de la aplicación de PCA
La aplicación de PCA se menciona como un paso final del preprocesamiento.
## 1
Según las
mejores prácticas documentadas, el orden es correcto siempre que se realice después de la
estandarización.
## 21
Sin embargo, el criterio para elegir el número de componentes no está
detallado en el código actual. Los proyectos similares recomiendan retener componentes que
expliquen entre el 80% y el 95% de la varianza acumulada.
## 8
Un error común es reducir a solo 2
dimensiones para visualización y usar esos 2 componentes para el clustering, lo cual suele
descartar demasiada información útil (varianza crítica) necesaria para separar estados de

ánimo sutiles.
## 23
Validación y crítica de la metodología planificada
La metodología basada en K-means y PCA es un estándar de la industria debido a su eficiencia
y escalabilidad, factores críticos para un dataset de 86,000 registros.
## 11
No obstante, presenta
limitaciones teóricas que deben abordarse.
K-means frente a alternativas superiores
K-means es un algoritmo de "asignación dura" que asume que los clusters son esféricos y de
densidad similar.
## 27
En el dominio de la música, los estados de ánimo no tienen fronteras
discretas; una canción puede ser simultáneamente "triste" y "relajante".
## 4
## 1.
Gaussian Mixture Models (GMM): La investigación en MIR sugiere que los GMM son
superiores para modelar preferencias musicales debido a su enfoque probabilístico ("soft
clustering").
## 4
GMM permite que una pista pertenezca parcialmente a múltiples clusters, lo
cual refleja mejor la realidad perceptiva de las canciones que fusionan estados de ánimo.
## 4
## 2.
DBSCAN: Aunque es excelente para identificar ruido y clusters de formas irregulares, no
se recomienda como opción principal para este dataset debido a la alta dimensionalidad
de las características de Spotify.
## 27
En espacios de alta dimensión, la densidad se vuelve
uniforme (la "maldición de la dimensionalidad"), lo que dificulta que DBSCAN encuentre
fronteras claras.
## 27
## 3.
Clustering Espectral: Es útil para capturar estructuras no convexas, pero su complejidad
computacional es demasiado alta para 86,000 canciones, siendo inviable sin un
muestreo agresivo previo.
## 32
El uso de PCA antes del clustering
La decisión de aplicar PCA antes del clustering es correcta y recomendada por múltiples
fuentes.
## 8
Sus beneficios principales incluyen:
## ●
Decorrelación: Elimina la redundancia entre energía y sonoridad, evitando el sesgo de
distancia.
## 8
## ●
Reducción de Ruido: Al eliminar los componentes con menor varianza, se filtran
pequeñas fluctuaciones que no contribuyen a la estructura macroscópica de los estados
de ánimo.
## 34
## ●
Eficiencia: Reduce el tiempo de cómputo para algoritmos que dependen de cálculos de
distancia intensivos.
## 35
Sin embargo, el riesgo metodológico es la "suposición de varianza como relevancia".
## 23
A veces,
la característica que mejor separa dos estados de ánimo específicos (ej. una pequeña variación
en la clave musical) tiene una varianza baja y podría ser descartada por PCA.
## 23
Se recomienda
validar los resultados del clustering en el espacio reducido frente al espacio original

estandarizado.
## 25
Riesgos y limitaciones metodológicas anticipadas
Un riesgo crítico es la interpretación semántica. El equipo planea usar el Modelo de Russell
## (1980).
## 1
Este modelo es robusto pero simplista, ya que solo considera dos dimensiones:
valencia (placer) y activación (arousal/energía).
## 2
## ●
Limitación: Canciones con perfiles idénticos de valencia y energía pueden ser percibidas
de forma distinta según su instrumentalness o speechiness.
## 12
Por ejemplo, una pista de
metal agresiva y un discurso político apasionado podrían compartir coordenadas de alta
energía y baja valencia, pero pertenecen a clusters funcionales distintos.
## 12
## ●
Mejora Sugerida: No basar la interpretación únicamente en los ejes X-Y de Russell. Se
deben calcular las medias de todas las variables originales para cada cluster y realizar
una validación cruzada con la variable track_genre (que debe mantenerse fuera del
modelo pero usarse como etiqueta de referencia).
## 21
Librerías de Python recomendadas
Para implementar un pipeline de clustering de grado profesional en el entorno de Google
Colab, se recomiendan las siguientes librerías justificadas por su integración y rendimiento.
Preprocesamiento y Análisis Exploratorio
## ●
Pandas & NumPy: Estándares para la manipulación de datos tabulares y operaciones
matriciales.
## 1
## ●
SciPy (stats): Fundamental para aplicar transformaciones de potencia (Box-Cox o
Yeo-Johnson) que corrigen la asimetría de variables como instrumentalness.
## 10
## ●
Scikit-learn (preprocessing): Contiene implementaciones optimizadas de
StandardScaler, RobustScaler y PowerTransformer.
## 20
Reducción de Dimensionalidad y Visualización Avanzada
## ●
Scikit-learn (decomposition): Para PCA y KernelPCA.
## 25
## ●
UMAP-learn: Altamente superior a t-SNE para visualizar clusters de música. UMAP es
más rápido, escala mejor a grandes volúmenes de datos y preserva mejor la estructura
global del dataset (la relación entre los grupos).
## 4
Clustering y Modelado
## ●
Scikit-learn (cluster): Ofrece MiniBatchKMeans, que es una variante de K-means que
procesa los datos en pequeños grupos, lo que lo hace ideal para reducir el uso de
memoria en datasets de más de 50,000 registros.
## 27
## ●
Scikit-learn (mixture): Para la implementación de Gaussian Mixture Models (GMM) si se

desea un enfoque probabilístico.
## 29
Evaluación de Clusters
## ●
Yellowbrick: Es la librería diagnóstica por excelencia. Proporciona visualizadores como
KElbowVisualizer y SilhouetteVisualizer que se integran directamente con Scikit-learn
para facilitar la elección de  mediante diagnósticos visuales intuitivos.
## 44
## ●
Scikit-learn (metrics): Para el cálculo numérico del coeficiente de silueta, el índice de
Davies-Bouldin y el índice de Calinski-Harabasz.
## 47
Visualización de Resultados
## ●
Seaborn & Matplotlib: Para la creación de diagramas de radar (radar charts) que
muestren el perfil promedio de cada cluster en múltiples dimensiones simultáneamente.
## 6
## ●
Plotly: Crucial para crear scatter plots 3D interactivos que permitan rotar el espacio de
los componentes principales y explorar canciones individuales mediante "hover tools".
## 7
Guía óptima paso a paso para la implementación del
modelo
Basado en las deficiencias detectadas y las mejores prácticas de los proyectos de referencia,
esta es la hoja de ruta recomendada para llevar el proyecto desde su estado actual hasta la
fase de interpretación.
Paso 1: Refinamiento del preprocesamiento (Acciones inmediatas)
Antes de avanzar al modelo, se deben corregir los sesgos estructurales en los datos.
## 1.
Limpieza Final de Nulos: Ejecutar df.dropna(subset=['artists', 'album_name',
'track_name']) para evitar errores en las proyecciones de visualización.
## 10
## 2.
Transformación de Asimetría (Skewness): Las variables instrumentalness, speechiness
y liveness deben transformarse para que su distribución sea más equitativa. Se
recomienda aplicar una transformación de raíz cuadrada o logarítmica ().
## 10
## 3.
Circular Encoding: Implementar la transformación de seno y coseno para key y
time_signature.
## 13
## 4.
Estandarización Robusta: Reemplazar MinMaxScaler por StandardScaler en todas las
variables numéricas. Esto preparará el dataset para un PCA efectivo, asegurando que
todas las dimensiones tengan la misma importancia relativa inicial.
## 16
Paso 2: Análisis de Componentes Principales (PCA)
El objetivo es comprimir las 12+ variables en un conjunto menor de componentes no

correlacionados.
## 1.
Ajuste del Modelo: Instanciar PCA(n_components=None) para analizar el espectro
completo de varianza.
## 2.
Gráfico de Varianza Acumulada (Scree Plot): Visualizar el porcentaje de información
que aporta cada componente.
## 3.
Criterio de Selección: Retener el número de componentes necesarios para explicar al
menos el 90% de la varianza (basado en benchmarks, esto suele ser entre 6 y 8
componentes).
## 8
## 4.
Interpretación de Componentes: Analizar la carga de las variables originales en cada
componente (Loadings). Esto permite saber, por ejemplo, si el PC1 representa la
"Intensidad Acústica" y el PC2 la "Complejidad Rítmica".
## 21
Paso 3: Determinación del número óptimo de clusters ()
Se deben utilizar métricas convergentes para evitar la selección arbitraria de .
## 1.
Método del Codo (Elbow): Utilizar KElbowVisualizer de Yellowbrick. El "codo" es el punto
donde la reducción de la inercia (WSS) deja de ser significativa.
## 26
## 2.
Análisis de Silueta: Utilizar SilhouetteVisualizer. Un buen  es aquel donde todos los
clusters tienen una puntuación de silueta por encima del promedio y el tamaño de los
clusters es relativamente equilibrado.
## 8
## 3.
Índice de Davies-Bouldin: Buscar el valor de  que minimice este índice, lo que indica
grupos más compactos y mejor separados entre sí.
## 48
Paso 4: Implementación y Caracterización de Clusters
Una vez definido  (probablemente entre 5 y 10), se procede a la ejecución final.
## 1.
Ejecución: Utilizar MiniBatchKMeans(n_clusters=K, init='k-means++', random_state=42)
para garantizar eficiencia y convergencia estable.
## 27
## 2.
Cálculo de Perfiles Prototípicos: Calcular la media de las características acústicas
originales para cada cluster. Esto es vital porque los componentes de PCA no tienen un
significado físico directo.
## 3.
Mapeo Semántico (Validación Russell): Situar los centroides de los clusters en el plano
Valence-Energy.
## ○
Alta Energía, Alta Valencia: Clusters "Alegres / De Fiesta".
## 3
## ○
Alta Energía, Baja Valencia: Clusters "Agresivos / Intensos".
## 3
## ○
Baja Energía, Alta Valencia: Clusters "Pacíficos / Relajantes".
## 3
## ○
Baja Energía, Baja Valencia: Clusters "Melancólicos / Tristes".
## 3

Paso 5: Validación Cruzada y Visualización
La etapa final garantiza que los grupos encontrados tengan coherencia con el mundo real.
## 1.
Visualización Proyectiva con UMAP: Reducir las dimensiones de los componentes de
PCA a 2D y colorear por cluster ID. Si los grupos se ven como "islas" separadas, el modelo
es robusto.
## 41
## 2.
Análisis de Pureza de Género: Crear tablas de contingencia entre el Cluster ID y el
track_genre. Identificar qué géneros musicales predominan en cada grupo para validar si
el clustering descubrió estructuras musicales existentes.
## 1
## 3.
Auditoría Manual de Pistas: Seleccionar 5 canciones aleatorias por cluster y escuchar
30 segundos de cada una para verificar subjetivamente si el estado de ánimo asignado
es correcto. Este es un paso de control de calidad común en MIR.
## 6
Conclusiones y recomendaciones estratégicas
La segmentación de canciones basada en audio es una herramienta poderosa que permite
descubrir relaciones emocionales invisibles para los metadatos convencionales. El éxito de este
proyecto depende de la fidelidad con la que los datos numéricos representen la topología de la
música.
Síntesis de hallazgos críticos
La investigación ha demostrado que la valencia, la energía y la acusticidad son los
discriminadores más potentes para identificar estados de ánimo en el ecosistema de Spotify.
## 2

Sin embargo, la inclusión de speechiness e instrumentalness es el factor diferenciador que
separa la música funcional de la música de escucha pasiva o contenidos hablados.
## 12
El mayor riesgo identificado en la metodología actual del equipo es el tratamiento de variables
categóricas musicales. La transición hacia una codificación cíclica es obligatoria para capturar
la proximidad armónica real.
## 13
Asimismo, la migración de MinMaxScaler a StandardScaler
garantizará que el PCA y el clustering no se vean sesgados por la presencia de canciones con
tempos o sonoridades extremas.
## 16
Recomendaciones finales para el equipo
## 1.
Priorizar la Varianza sobre la Simplicidad: No reducir el modelo a solo 2 dimensiones
de PCA si eso implica perder el 20% de la varianza. Es preferible un modelo con 6
componentes que sea más preciso a uno con 2 que sea más fácil de graficar.
## 23
## 2.
Implementar Validación Probabilística: Si el tiempo lo permite, comparar el resultado
de K-means con un modelo de GMM. La capacidad de asignar una canción a un estado
de ánimo con un porcentaje de probabilidad es una característica de alto valor para
sistemas de recomendación modernos.
## 4
## 3.
Considerar el Contexto Lírico (Futuro): Reconocer en el informe final que, si bien el

audio es un motor emocional potente, las letras de las canciones a menudo actúan como
un contrapunto (ej. canciones alegres con letras tristes).
## 33
Se recomienda proponer la
integración de modelos de NLP (como BERT) en etapas futuras para refinar la precisión
del estado de ánimo.
## 33
Siguiendo esta hoja de ruta fundamentada en evidencia de proyectos exitosos y principios
sólidos de ciencia de datos, el equipo de la Universidad Nacional de Colombia podrá producir
una segmentación de canciones de alta fidelidad que refleje de manera auténtica el paisaje
emocional del catálogo musical de Spotify.
Obras citadas
- proyecto_mineria_datos_claude.md
- Content filtering methods for music recommendation: A review - arXiv, fecha de
acceso: marzo 25, 2026, https://arxiv.org/html/2507.02282v1
- Music we move to: Spotify audio features and reasons for listening - PMC, fecha
de acceso: marzo 25, 2026, https://pmc.ncbi.nlm.nih.gov/articles/PMC9522267/
- CONTENT-BASED USER MODELS: MODELING THE MANY ..., fecha de acceso:
marzo 25, 2026, https://dbis.uibk.ac.at/sites/default/files/2018-12/ismir18.pdf
## 5. CONTENT-BASED USER MODELS: MODELING THE MANY FACES OF MUSICAL
PREFERENCE - Eva Zangerle, fecha de acceso: marzo 25, 2026,
https://evazangerle.at/publication/zangerle-ismir-2018/zangerle-ismir-2018.pdf
- Clustering Spotify Tracks Based on Song Features | by Roman Lakner | INST414 -
Medium, fecha de acceso: marzo 25, 2026,
https://medium.com/inst414-data-science-tech/clustering-spotify-tracks-based-
on-song-features-e80af3dd9a18
- Spotimoji: Predicting Music Moods via Spotify - Kaggle, fecha de acceso: marzo
## 25, 2026,
https://www.kaggle.com/code/armanmehdikazmi/spotimoji-predicting-music-mo
ods-via-spotify
- Clustering Spotify Songs with Unsupervised Learning: PCA and K‑Means in Action
| by Avesh Srivastava | Jul, 2025, fecha de acceso: marzo 25, 2026,
https://avesh-srivastava.medium.com/unsupervised-learning-in-machine-learnin
g-clustering-and-dimensionality-reduction-in-action-0a2b0d5bff3e
- arXiv:2101.02051v1 [cs.IR] 6 Jan 2021, fecha de acceso: marzo 25, 2026,
https://arxiv.org/pdf/2101.02051
- Spotify Songs Clustering - Kaggle, fecha de acceso: marzo 25, 2026,
https://www.kaggle.com/code/lailamasoud/spotify-songs-clustering
- Clustering Spotify Songs by Audio Features - Kaggle, fecha de acceso: marzo 25,
## 2026,
https://www.kaggle.com/code/abbadchamma/clustering-spotify-songs-by-audio
## -features
- Building Mood-Based Spotify Playlists using K-Means Clustering - veeral does
data, fecha de acceso: marzo 25, 2026,
https://veeraldoesdata.com/spotify-mood-playlists/

- ✨Cyclic Encoding: Sine and Cosine Transformations for Periodic Features   |
Kaggle, fecha de acceso: marzo 25, 2026,
https://www.kaggle.com/discussions/general/491296
- Cyclical Encoding: An Alternative to One-Hot Encoding for Time ..., fecha de
acceso: marzo 25, 2026,
https://towardsdatascience.com/cyclical-encoding-an-alternative-to-one-hot-en
coding-for-time-series-features-4db46248ebba/
## 15. DETECTING ANCIENT AGRICULTURAL TERRACES WITH DEEP LEARNING: A DATA
## FUSION APPROACH FROM THE BOZBURUN PENINSULA A THESIS SUBMITTE,
fecha de acceso: marzo 25, 2026,
https://open.metu.edu.tr/bitstream/handle/11511/115149/10734611.pdf
- Data Scaling 101: StandardScaler vs MinMaxScaler | by Mohammad Soroush
Esnaashari, fecha de acceso: marzo 25, 2026,
https://pub.towardsai.net/data-scaling-101-standardscaler-vs-minmaxscaler-e8f7
## 8d77283f
- MinMax vs Standard vs Robust Scaler: Which One Wins for Skewed Data?, fecha
de acceso: marzo 25, 2026,
https://machinelearningmastery.com/minmax-vs-standard-vs-robust-scaler-whic
h-one-wins-for-skewed-data/
- When to use min-max-scalar and standard-scalar? - Stack Overflow, fecha de
acceso: marzo 25, 2026,
https://stackoverflow.com/questions/49408371/when-to-use-min-max-scalar-an
d-standard-scalar
- Feature Scaling in Machine Learning- The What, When, and Why - ProjectPro,
fecha de acceso: marzo 25, 2026,
https://www.projectpro.io/article/feature-scaling-in-machine-learning/990
- When to use MinMaxScaler vs StandardScaler - Kaggle, fecha de acceso: marzo
25, 2026, https://www.kaggle.com/discussions/questions-and-answers/529881
- Kmean and PCA in music genre - RPubs, fecha de acceso: marzo 25, 2026,
https://rpubs.com/kstudent/Kmeans_PCA
- Spotify song attributes clustering analysis - RPubs, fecha de acceso: marzo 25,
## 2026,
https://rpubs.com/Rafal_Misiorski/Spotify_song_attributes_clustering_analysis
- Limitations of Clustering with PCA and Correlated Noise - PMC - NIH, fecha de
acceso: marzo 25, 2026, https://pmc.ncbi.nlm.nih.gov/articles/PMC11338589/
- Attention-Driven Clustering of Programming Problem Difficulty Using Statistical
and Machine Learning Techniques - IEEE Xplore, fecha de acceso: marzo 25,
2026, https://ieeexplore.ieee.org/iel8/6287639/10820123/11151575.pdf
- How would PCA help with a k-means clustering analysis? - Stats StackExchange,
fecha de acceso: marzo 25, 2026,
https://stats.stackexchange.com/questions/157621/how-would-pca-help-with-a-k
## -means-clustering-analysis
- K-Means Clustering Explained Like You're Grouping Your Spotify Playlist (But
Technically Right Too!) | by Krimatrivedi | Medium, fecha de acceso: marzo 25,
## 2026,

https://medium.com/@krimatrivedi1/k-means-clustering-explained-like-youre-gr
ouping-your-spotify-playlist-but-technically-right-too-4cd290636c5f
- Introduction to Clustering Algorithms: Concepts, Applications, and Key
Algorithms, fecha de acceso: marzo 25, 2026,
https://deepfa.ir/en/blog/introduction-to-clustering-algorithms-concepts-applicat
ions-key-algorithms
- AC209A Final Project - Group 137, fecha de acceso: marzo 25, 2026,
https://suton5.github.io/recsys137/
- Clustering of Temporal and Visual Data: Recent Advancements - MDPI, fecha de
acceso: marzo 25, 2026, https://www.mdpi.com/2306-5729/11/1/7
- Tracking Customer Segments in Alternative Finance using time-evolving Cluster
Analysis, fecha de acceso: marzo 25, 2026,
https://thesis.eur.nl/pub/52256/Aerts.pdf
- A comparative study of K-Means, DBSCAN and OPTICS - ResearchGate, fecha de
acceso: marzo 25, 2026,
https://www.researchgate.net/publication/304358942_A_comparative_study_of_K
-Means_DBSCAN_and_OPTICS
- Music Recommendation System using Machine Learning | by Ashutosh Gera |
Medium, fecha de acceso: marzo 25, 2026,
https://medium.com/@ashu19/music-recommendation-system-using-machine-le
arning-8bc8cc52d143
- Modeling data for a Spotify Recommender System | by David Hernandez -
Medium, fecha de acceso: marzo 25, 2026,
https://medium.com/@david.de.hernandez/modeling-data-for-a-spotify-recomm
ender-system-3056997a0fc5
## 34. UNSUPERVISED LEARNING OF LOCAL FEATURES FOR MUSIC CLASSIFICATION -
ISMIR 2012, fecha de acceso: marzo 25, 2026,
https://ismir2012.ismir.net/event/papers/139_ISMIR_2012.pdf
- How can dimensionality reduction techniques like PCA assist audio search? -
Milvus, fecha de acceso: marzo 25, 2026,
https://milvus.io/ai-quick-reference/how-can-dimensionality-reduction-technique
s-like-pca-assist-audio-search
- Alternative Methods for Deriving Emotion Metrics in the Spotify®
Recommendation Algorithm - SMU Scholar, fecha de acceso: marzo 25, 2026,
https://scholar.smu.edu/cgi/viewcontent.cgi?article=1197&context=datasciencerev
iew
- GitHub - chingisooinar/Clustering-my-songs-on-Spotify: Exploring Audio
Features, classifying into moods and building a Machine Learning Approach,
fecha de acceso: marzo 25, 2026,
https://github.com/chingisooinar/Clustering-my-songs-on-Spotify
- Spotify Tracks Dataset - Kaggle, fecha de acceso: marzo 25, 2026,
https://www.kaggle.com/datasets/yashdev01/spotify-tracks-dataset
- Cluster Analysis on Spotify Data - AWS, fecha de acceso: marzo 25, 2026,
https://rstudio-pubs-static.s3.amazonaws.com/604869_8399a2cf0e4a419da6272
## 452c3d6a6d3.html

- Music Genre Classification: A Machine Learning Exercise | by Juan Francisco
Leonhardt, fecha de acceso: marzo 25, 2026,
https://medium.com/@juanfraleonhardt/music-genre-classification-a-machine-le
arning-exercise-9c83108fd2bb
- Dimension Reduction PCA, tSNE, UMAP, Integration - Babraham Bioinformatics,
fecha de acceso: marzo 25, 2026,
https://www.bioinformatics.babraham.ac.uk/training/10XRNASeq/Dimension%20R
eduction.pdf
- Dimensionality Reduction: PCA, t-SNE, and UMAP | by Aastha Varma - Medium,
fecha de acceso: marzo 25, 2026,
https://medium.com/@aastha.code/dimensionality-reduction-pca-t-sne-and-um
ap-41d499da2df2
- Analysis of machine learning-based music recommendation system using Spotify
datasets, fecha de acceso: marzo 25, 2026,
https://www.researchgate.net/publication/382297001_Analysis_of_machine_learni
ng-based_music_recommendation_system_using_Spotify_datasets
- Yellowbrick — Clustering Evaluation Examples - Kaggle, fecha de acceso: marzo
## 25, 2026,
https://www.kaggle.com/code/kautumn06/yellowbrick-clustering-evaluation-exa
mples
- Model Evaluation and Visualization with Yellowbrick » Dezlearn » Learn IT Easy,
fecha de acceso: marzo 25, 2026,
https://www.dezlearn.com/model-evaluation-and-visualization-with-yellowbrick/
- Clustering Visualizers — Yellowbrick v1.5 documentation, fecha de acceso: marzo
25, 2026, https://www.scikit-yb.org/en/latest/api/cluster/index.html
- The Silhouette coefficient and the Davies-Bouldin index are more informative than
Dunn index, Calinski-Harabasz index, Shannon entropy, and Gap statistic for
unsupervised clustering internal evaluation of two convex clusters - PeerJ, fecha
de acceso: marzo 25, 2026, https://peerj.com/articles/cs-3309/
- A New Index for Clustering Evaluation Based on Density Estimation - arXiv, fecha
de acceso: marzo 25, 2026, https://arxiv.org/html/2207.01294v4
- Enhancing Music Data Clustering: An Empirical Analysis for Music Clustering and
Scaling Optimization - IEEE Xplore, fecha de acceso: marzo 25, 2026,
https://ieeexplore.ieee.org/document/10454979/
- StandardScaler, MinMaxScaler and RobustScaler techniques - ML -
GeeksforGeeks, fecha de acceso: marzo 25, 2026,
https://www.geeksforgeeks.org/machine-learning/standardscaler-minmaxscaler-
and-robustscaler-techniques-ml/
- 7 Evaluation Metrics for Clustering Algorithms | Towards Data Science, fecha de
acceso: marzo 25, 2026,
https://towardsdatascience.com/7-evaluation-metrics-for-clustering-algorithms-
bdc537ff54d2/
- A novel K-means and K-medoids algorithms for clustering non-spherical-shape
clusters non-sensitive to outliers | Request PDF - ResearchGate, fecha de acceso:
marzo 25, 2026,

https://www.researchgate.net/publication/381025833_A_novel_K-means_and_K-
medoids_algorithms_for_clustering_non-spherical-shape_clusters_non-sensitive
## _to_outliers
- (PDF) Music Mood Prediction Based on Spotify's Audio Features Using Logistic
Regression, fecha de acceso: marzo 25, 2026,
https://www.researchgate.net/publication/370450676_Music_Mood_Prediction_B
ased_on_Spotify's_Audio_Features_Using_Logistic_Regression
- (PDF) The Contribution of Lyrics and Acoustics to Collaborative Understanding of
Mood, fecha de acceso: marzo 25, 2026,
https://www.researchgate.net/publication/361948988_The_Contribution_of_Lyrics
_and_Acoustics_to_Collaborative_Understanding_of_Mood
- The Contribution of Lyrics and Acoustics to Collaborative Understanding of
Mood, fecha de acceso: marzo 25, 2026,
https://research.atspotify.com/2022/07/the-contribution-of-lyrics-and-acoustics-
to-collaborative-understanding-of-mood