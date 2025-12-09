"""
🚢 PROYECTO: CLASIFICACIÓN DE SUPERVIVENCIA EN EL TITANIC
==========================================================

Autor: Pedro Puchulu
Fecha: Diciembre 2024
Descripción: Pipeline completo de Machine Learning para predecir la supervivencia
             de pasajeros del Titanic usando scikit-learn.

VERSIÓN MODIFICADA: Solo guarda gráficos, no los muestra en pantalla
"""

# ============================================================================
# IMPORTACIONES
# ============================================================================

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Backend sin GUI para evitar bloqueos
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    roc_auc_score,
    roc_curve
)

import warnings
warnings.filterwarnings('ignore')


# ============================================================================
# CONFIGURACIÓN
# ============================================================================

# Configuración de visualización
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# Seed para reproducibilidad
RANDOM_STATE = 42


# ============================================================================
# FUNCIONES
# ============================================================================

def load_data():
    """Cargar dataset del Titanic desde seaborn"""
    print("📦 Cargando datos...")
    df = sns.load_dataset('titanic')
    print(f"✅ Datos cargados: {df.shape[0]} filas, {df.shape[1]} columnas\n")
    return df


def prepare_data(df):
    """Preparar datos para modelado"""
    print("🔧 Preparando datos...")
    
    # Seleccionar features
    features = ['pclass', 'sex', 'age', 'sibsp', 'parch', 'fare']
    target = 'survived'
    
    X = df[features].copy()
    y = df[target].copy()
    
    print(f"✅ Features seleccionados: {features}")
    print(f"✅ Variable objetivo: {target}\n")
    
    return X, y


def create_preprocessor():
    """Crear pipeline de preprocesamiento"""
    print("⚙️ Creando pipeline de preprocesamiento...")
    
    # Definir features
    numeric_features = ['age', 'fare', 'sibsp', 'parch']
    categorical_features = ['sex', 'pclass']
    
    # Pipeline numérico
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    # Pipeline categórico
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])
    
    # Combinar
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ])
    
    print("✅ Pipeline creado\n")
    return preprocessor


def train_models(X_train, y_train, preprocessor):
    """Entrenar múltiples modelos"""
    print("🤖 Entrenando modelos...\n")
    
    models = {}
    
    # 1. Random Forest
    print("   Entrenando Random Forest...")
    rf_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(
            n_estimators=300,
            max_depth=10,
            min_samples_split=5,
            random_state=RANDOM_STATE
        ))
    ])
    rf_pipeline.fit(X_train, y_train)
    models['Random Forest'] = rf_pipeline
    print("   ✅ Random Forest completado")
    
    # 2. Logistic Regression
    print("   Entrenando Logistic Regression...")
    lr_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE
        ))
    ])
    lr_pipeline.fit(X_train, y_train)
    models['Logistic Regression'] = lr_pipeline
    print("   ✅ Logistic Regression completado")
    
    # 3. Gradient Boosting
    print("   Entrenando Gradient Boosting...")
    gb_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.1,
            max_depth=5,
            random_state=RANDOM_STATE
        ))
    ])
    gb_pipeline.fit(X_train, y_train)
    models['Gradient Boosting'] = gb_pipeline
    print("   ✅ Gradient Boosting completado\n")
    
    return models


def evaluate_models(models, X_test, y_test):
    """Evaluar todos los modelos"""
    print("📊 Evaluando modelos...\n")
    
    results = []
    
    for name, model in models.items():
        # Predicciones
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # Métricas
        accuracy = accuracy_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_pred_proba)
        
        results.append({
            'Modelo': name,
            'Accuracy': accuracy,
            'AUC-ROC': auc
        })
        
        print(f"   {name}:")
        print(f"      Accuracy: {accuracy:.4f}")
        print(f"      AUC-ROC: {auc:.4f}\n")
    
    # Crear DataFrame de resultados
    results_df = pd.DataFrame(results).sort_values('Accuracy', ascending=False)
    
    return results_df


def plot_comparison(results_df, save_path='results_comparison.png'):
    """Graficar comparación de modelos"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Accuracy
    axes[0].barh(results_df['Modelo'], results_df['Accuracy'], 
                 color=['#4ecdc4', '#95e1d3', '#f38181'])
    axes[0].set_xlabel('Accuracy', fontsize=12)
    axes[0].set_title('Comparación de Accuracy', fontsize=14, fontweight='bold')
    
    for i, v in enumerate(results_df['Accuracy']):
        axes[0].text(v + 0.005, i, f'{v:.4f}', va='center', fontweight='bold')
    
    # AUC-ROC
    axes[1].barh(results_df['Modelo'], results_df['AUC-ROC'], 
                 color=['#4ecdc4', '#95e1d3', '#f38181'])
    axes[1].set_xlabel('AUC-ROC', fontsize=12)
    axes[1].set_title('Comparación de AUC-ROC', fontsize=14, fontweight='bold')
    
    for i, v in enumerate(results_df['AUC-ROC']):
        axes[1].text(v + 0.005, i, f'{v:.4f}', va='center', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ Gráfico guardado: {save_path}")


def plot_confusion_matrix(model, X_test, y_test, save_path='confusion_matrix.png'):
    """Graficar matriz de confusión"""
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=['No Sobrevivió', 'Sobrevivió'],
                yticklabels=['No Sobrevivió', 'Sobrevivió'])
    plt.ylabel('Real', fontsize=12)
    plt.xlabel('Predicción', fontsize=12)
    plt.title('Matriz de Confusión - Mejor Modelo', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ Matriz de confusión guardada: {save_path}")


def plot_roc_curves(models, X_test, y_test, save_path='roc_curves.png'):
    """Graficar curvas ROC"""
    plt.figure(figsize=(10, 8))
    
    for name, model in models.items():
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        auc = roc_auc_score(y_test, y_pred_proba)
        
        plt.plot(fpr, tpr, label=f'{name} (AUC = {auc:.3f})', linewidth=2)
    
    plt.plot([0, 1], [0, 1], 'k--', label='Random (AUC = 0.5)', linewidth=2)
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('Curvas ROC - Comparación de Modelos', fontsize=14, fontweight='bold')
    plt.legend(loc='lower right', fontsize=11)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ Curvas ROC guardadas: {save_path}")


# ============================================================================
# FUNCIÓN PRINCIPAL
# ============================================================================

def main():
    """Ejecutar pipeline completo"""
    print("="*70)
    print("🚢 PROYECTO: CLASIFICACIÓN DE SUPERVIVENCIA EN EL TITANIC")
    print("="*70)
    print()
    
    # 1. Cargar datos
    df = load_data()
    
    # 2. Preparar datos
    X, y = prepare_data(df)
    
    # 3. Split train/test
    print("📊 Dividiendo datos (80/20)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    print(f"✅ Train: {len(X_train)} | Test: {len(X_test)}\n")
    
    # 4. Crear preprocessor
    preprocessor = create_preprocessor()
    
    # 5. Entrenar modelos
    models = train_models(X_train, y_train, preprocessor)
    
    # 6. Evaluar modelos
    results_df = evaluate_models(models, X_test, y_test)
    
    # 7. Mostrar mejor modelo
    best_model_name = results_df.iloc[0]['Modelo']
    print("="*70)
    print(f"🏆 MEJOR MODELO: {best_model_name}")
    print(f"   Accuracy: {results_df.iloc[0]['Accuracy']:.4f}")
    print(f"   AUC-ROC: {results_df.iloc[0]['AUC-ROC']:.4f}")
    print("="*70)
    print()
    
    # 8. Generar visualizaciones
    print("📊 Generando visualizaciones...\n")
    plot_comparison(results_df)
    plot_confusion_matrix(models[best_model_name], X_test, y_test)
    plot_roc_curves(models, X_test, y_test)
    
    print()
    
    # 9. Classification Report
    print("="*70)
    print("📋 CLASSIFICATION REPORT DEL MEJOR MODELO:")
    print("="*70)
    best_model = models[best_model_name]
    y_pred = best_model.predict(X_test)
    print(classification_report(y_test, y_pred, 
                                target_names=['No Sobrevivió', 'Sobrevivió']))
    
    print("\n✅ Pipeline completado exitosamente!")
    print("\n📁 Archivos generados:")
    print("   • results_comparison.png")
    print("   • confusion_matrix.png")
    print("   • roc_curves.png")
    print("="*70)
    
    return models, results_df


# ============================================================================
# EJECUTAR
# ============================================================================

if __name__ == "__main__":
    models, results = main()
