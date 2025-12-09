# 🚢 Proyecto: Clasificación de Supervivencia en el Titanic

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0+-orange.svg)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Proyecto de Machine Learning para predecir la supervivencia de pasajeros del Titanic utilizando técnicas profesionales de Data Science y pipelines de scikit-learn.

---

## 📋 Tabla de Contenidos

- [Descripción](#descripción)
- [Características](#características)
- [Requisitos](#requisitos)
- [Instalación](#instalación)
- [Uso](#uso)
- [Resultados](#resultados)
- [Estructura del Proyecto](#estructura-del-proyecto)
- [Tecnologías](#tecnologías)
- [Autor](#autor)

---

## 📝 Descripción

Este proyecto implementa un pipeline completo de Machine Learning para resolver el problema clásico del Titanic: **predecir qué pasajeros sobrevivieron al desastre basándose en características demográficas y del viaje**.

El proyecto incluye:
- ✅ Análisis Exploratorio de Datos (EDA) completo
- ✅ Pipeline profesional de preprocesamiento
- ✅ Comparación de múltiples modelos (Random Forest, Logistic Regression, Gradient Boosting)
- ✅ Evaluación exhaustiva con múltiples métricas
- ✅ Visualizaciones profesionales

---

## ⭐ Características

- **Pipeline Reproducible**: Código modular y profesional usando scikit-learn Pipelines
- **Preprocesamiento Robusto**: Manejo automático de valores nulos, encoding y escalado
- **Múltiples Modelos**: Comparación de 3 algoritmos diferentes
- **Métricas Completas**: Accuracy, Precision, Recall, F1-Score, AUC-ROC
- **Visualizaciones**: Gráficos profesionales de resultados y análisis

---

## 📦 Requisitos

- Python 3.8 o superior
- Bibliotecas listadas en `requirements.txt`

---

## 🚀 Instalación

1. **Clonar el repositorio:**
```bash
git clone https://github.com/tu-usuario/titanic-classification.git
cd titanic-classification
```

2. **Crear entorno virtual (recomendado):**
```bash
python -m venv venv
source venv/bin/activate  # En Windows: venv\Scripts\activate
```

3. **Instalar dependencias:**
```bash
pip install -r requirements.txt
```

---

## 💻 Uso

### Opción 1: Ejecutar el Script Python

```bash
python titanic_model.py
```

Este script:
- Carga automáticamente los datos del Titanic desde seaborn
- Ejecuta todo el pipeline de preprocesamiento
- Entrena los 3 modelos
- Genera visualizaciones
- Muestra métricas de evaluación

### Opción 2: Usar el Jupyter Notebook

```bash
jupyter notebook titanic_classification_professional.ipynb
```

El notebook incluye:
- Explicaciones detalladas de cada paso
- Análisis exploratorio visual
- Comparación interactiva de modelos
- Conclusiones ejecutivas

---

## 📊 Resultados

### Comparación de Modelos

| Modelo | Accuracy | AUC-ROC |
|--------|----------|---------|
| **Random Forest** | **~81%** | **~86%** |
| Gradient Boosting | ~80% | ~85% |
| Logistic Regression | ~79% | ~84% |

### Variables Más Importantes

1. **Sexo (sex)** - Factor más determinante
2. **Tarifa (fare)** - Indicador de clase socioeconómica
3. **Edad (age)** - Los niños tuvieron mayor probabilidad de sobrevivir
4. **Clase (pclass)** - Primera clase tuvo mejor tasa de supervivencia

### Insights Clave

- ✅ La política "Mujeres y niños primero" se refleja claramente en los datos
- ✅ La clase socioeconómica fue un factor determinante en la supervivencia
- ✅ Los pasajeros con familias pequeñas tuvieron mejores probabilidades

---

## 📁 Estructura del Proyecto

```
titanic-classification/
│
├── titanic_classification_professional.ipynb   # Jupyter Notebook completo
├── titanic_model.py                            # Script Python ejecutable
├── requirements.txt                            # Dependencias del proyecto
├── README.md                                   # Este archivo
│
├── results/                                    # Resultados generados
│   ├── results_comparison.png
│   ├── confusion_matrix.png
│   └── roc_curves.png
│
└── data/                                       # (Opcional) Datos locales
    ├── train.csv
    └── test.csv
```

---

## 🛠️ Tecnologías

- **Python 3.8+**
- **pandas** - Manipulación de datos
- **numpy** - Operaciones numéricas
- **scikit-learn** - Machine Learning y pipelines
- **matplotlib** - Visualizaciones
- **seaborn** - Visualizaciones estadísticas
- **jupyter** - Notebooks interactivos

---

## 📈 Próximos Pasos

- [ ] Optimización de hiperparámetros con GridSearchCV
- [ ] Feature Engineering avanzado
- [ ] Implementación de ensembles (Voting, Stacking)
- [ ] Validación cruzada (K-Fold)
- [ ] Deploy del modelo con Flask/FastAPI

---

## 👤 Autor

**Pedro Puchulu**

- GitHub: [@tu-usuario](https://github.com/tu-usuario)
- LinkedIn: [Tu perfil](https://linkedin.com/in/tu-perfil)
- Email: tu-email@ejemplo.com

---

## 📄 Licencia

Este proyecto está bajo la Licencia MIT. Ver el archivo `LICENSE` para más detalles.

---

## 🙏 Agradecimientos

- Dataset del Titanic proporcionado por [Kaggle](https://www.kaggle.com/c/titanic)
- Comunidad de Data Science por sus valiosas contribuciones

---

## 📞 Contacto

¿Preguntas o sugerencias? No dudes en abrir un Issue o contactarme directamente.

---

⭐ **Si este proyecto te fue útil, considera darle una estrella!** ⭐
