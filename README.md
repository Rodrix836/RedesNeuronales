# Redes neuronales desde cero · P4H Bionics

Prácticas del programa **Introduction to Neural Networks and Deep Learning** de P4H Bionics (nov. 2025 – abr. 2026). Implemento cada pieza de una red neuronal con **Python y NumPy**, sin frameworks de deep learning: preparación de datos, funciones de activación, propagación hacia adelante, función de pérdida, backpropagation y gradiente descendente.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=flat-square)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Google Colab](https://img.shields.io/badge/Google%20Colab-F9AB00?style=flat-square&logo=googlecolab&logoColor=white)

## Cuadernos

| # | Cuaderno | Qué hace | Abrir |
|:-:|:--|:--|:-:|
| 01 | [Normalización y escalado](notebooks/01_normalizacion_escalado.ipynb) | Min-Max a [0, 1] y Z-score con scikit-learn sobre edad y salario. | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Rodrix836/RedesNeuronales/blob/main/notebooks/01_normalizacion_escalado.ipynb) |
| 02 | [Comparativa de normalizaciones](notebooks/02_normalizacion_comparativa.ipynb) | Min-Max [0, 1], Min-Max [-1, 1] y estandarización sobre 100 registros, con histogramas y diagramas de caja. | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Rodrix836/RedesNeuronales/blob/main/notebooks/02_normalizacion_comparativa.ipynb) |
| 03 | [Normalización de sensores](notebooks/03_normalizacion_sensores.ipynb) | Escala lecturas de temperatura y voltaje a su rango de operación antes de entrar a una neurona. | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Rodrix836/RedesNeuronales/blob/main/notebooks/03_normalizacion_sensores.ipynb) |
| 04 | [Funciones de activación](notebooks/04_funciones_activacion.ipynb) | Compara `math` y NumPy en rendimiento e implementa y grafica sigmoide, tanh y ReLU. | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Rodrix836/RedesNeuronales/blob/main/notebooks/04_funciones_activacion.ipynb) |
| 05 | [Propagación hacia adelante y backpropagation](notebooks/05_propagacion_adelante_y_backpropagation.ipynb) | Neurona que decide un crédito vehicular: forward, entropía cruzada, gradientes y entrenamiento. La pérdida baja de 0.43 a 0.12. | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Rodrix836/RedesNeuronales/blob/main/notebooks/05_propagacion_adelante_y_backpropagation.ipynb) |
| 06 | [Regresión logística con gradiente descendente](notebooks/06_regresion_logistica_gradiente_descendente.ipynb) | Entrena sobre datos sintéticos con y sin normalización y compara la pérdida: normalizar la reduce en un 96 %. | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Rodrix836/RedesNeuronales/blob/main/notebooks/06_regresion_logistica_gradiente_descendente.ipynb) |
| 07 | [Clasificador gato / no gato](notebooks/07_clasificador_gato_no_gato.ipynb) | Procesa una imagen (escala de grises, 64 × 64), la vectoriza y entrena una neurona con backpropagation. | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Rodrix836/RedesNeuronales/blob/main/notebooks/07_clasificador_gato_no_gato.ipynb) |
| 08 | [Examen final: clasificador binario](notebooks/08_examen_final_clasificador_binario.ipynb) | Examen de certificación: neurona simple con sigmoide, entropía cruzada y gradiente descendente, con reporte de cada iteración. | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Rodrix836/RedesNeuronales/blob/main/notebooks/08_examen_final_clasificador_binario.ipynb) |

Además, [`scripts/normalizacion_sensores.py`](scripts/normalizacion_sensores.py) es la versión en script del cuaderno 03.

## Cómo ejecutarlos

Ábrelos con el botón **Open in Colab**. Los cuadernos 07 y 08 leen imágenes desde Google Drive (`/content/drive/MyDrive/...`): monta tu Drive y cambia la ruta por la de tu imagen. Si el 08 no encuentra la imagen, genera una imagen sintética para poder ejecutarse; la salida guardada corresponde a esa imagen sintética.

## Autor

**Rodrigo Bravo Zapata** · Estudiante de Ingeniería de Sistemas e Informática (UTP)
[GitHub](https://github.com/Rodrix836) · [LinkedIn](https://www.linkedin.com/in/rodrigo-nicolas-santiago-bravo-zapata-885990385/)
