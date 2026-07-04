import pandas as pd
import matplotlib.pyplot as plt
import joblib

from ucimlrepo import fetch_ucirepo

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay,
)

print("=" * 60)
print("LABORATORIO UCV - MLP PARA BANK MARKETING")
print("=" * 60)

# 1. Cargar dataset desde UCI
print("\n[1] Cargando dataset Bank Marketing desde UCI...")

bank_marketing = fetch_ucirepo(id=222)

X = bank_marketing.data.features
y = bank_marketing.data.targets.squeeze()

print(f'Dimension de X: {X.shape}')
print(f'Dimension de y: {y.shape}')

print("\nPrimeras 5 filas de X:")
print(X.head())

# 2. Exploración inicial
print("\n[2] Exploracion inicial...")
df = X.copy()
df['target'] = y

print("\nInformacion del dataset:")
df.info()

print("\nDistribucion de la variable objetivo (normalizado):")
print(df['target'].value_counts(normalize=True))

# 3. Preparación de datos
print("\n[3] Preparando datos...")

numeric_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
categorical_features = X.select_dtypes(include=['object', 'category']).columns.tolist()

print(f'Variables numericas: {numeric_features}')
print(f'Variables categoricas: {categorical_features}')

target_encoder = LabelEncoder()
y_encoded = target_encoder.fit_transform(y)

print(f'\nClases: {list(target_encoder.classes_)}')
print(f'Ejemplo y codificado: {y_encoded[:10]}')

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features),
    ]
)

# 4. División entrenamiento / prueba
print("\n[4] Dividiendo datos en train/test...")
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.30,
    random_state=42,
    stratify=y_encoded,
)

print(f'Train: {X_train.shape}')
print(f'Test: {X_test.shape}')

# 5. Entrenamiento del Perceptrón Multicapa (16, 8)
print("\n[5] Entrenando MLP (16, 8)...")
mlp_model = MLPClassifier(
    hidden_layer_sizes=(16, 8),
    activation='relu',
    solver='adam',
    max_iter=300,
    random_state=42,
    early_stopping=True,
)

pipeline = Pipeline(
    steps=[
        ('preprocessor', preprocessor),
        ('model', mlp_model),
    ]
)

pipeline.fit(X_train, y_train)
print('[OK] Entrenamiento finalizado.')

# 6. Evaluación del modelo
print("\n[6] Evaluando modelo...")
y_pred = pipeline.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print(f'Accuracy : {accuracy:.4f}')
print(f'Precision: {precision:.4f}')
print(f'Recall   : {recall:.4f}')
print(f'F1-score : {f1:.4f}')

print("\nReporte de clasificacion:")
print(classification_report(y_test, y_pred, target_names=target_encoder.classes_))

# 7. Matriz de confusión
print("\n[7] Generando matriz de confusion...")
ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    display_labels=target_encoder.classes_,
)
plt.title('Matriz de confusion - MLP Bank Marketing')
plt.tight_layout()
plt.savefig('matriz_confusion_bank.png', dpi=100)
print("[OK] Matriz de confusion guardada como 'matriz_confusion_bank.png'")
plt.close()

# 8. Curva de pérdida
print("\n[8] Generando curva de perdida...")
loss_curve = pipeline.named_steps['model'].loss_curve_

plt.figure(figsize=(8, 5))
plt.plot(loss_curve)
plt.xlabel('Iteracion')
plt.ylabel('Loss')
plt.title('Curva de perdida del MLP')
plt.tight_layout()
plt.savefig('curva_perdida_bank.png', dpi=100)
print("[OK] Curva de perdida guardada como 'curva_perdida_bank.png'")
plt.close()

# 9. Comparación de arquitecturas
print("\n[9] Comparando 3 arquitecturas MLP...")
architectures = [
    (8,),
    (16, 8),
    (32, 16, 8),
]

results = []

for architecture in architectures:
    print(f"  Entrenando arquitectura {architecture}...")
    model = MLPClassifier(
        hidden_layer_sizes=architecture,
        activation='relu',
        solver='adam',
        max_iter=300,
        random_state=42,
        early_stopping=True,
    )

    pipe = Pipeline(
        steps=[
            ('preprocessor', preprocessor),
            ('model', model),
        ]
    )

    pipe.fit(X_train, y_train)
    predictions = pipe.predict(X_test)

    results.append({
        'architecture': str(architecture),
        'accuracy': accuracy_score(y_test, predictions),
        'precision': precision_score(y_test, predictions),
        'recall': recall_score(y_test, predictions),
        'f1_score': f1_score(y_test, predictions),
        'iterations': pipe.named_steps['model'].n_iter_,
    })

results_df = pd.DataFrame(results)
print("\nTabla comparativa de arquitecturas:")
print(results_df)

# Guardar tabla comparativa
results_df.to_csv('comparacion_arquitecturas_bank.csv', index=False)
print("[OK] Tabla guardada como 'comparacion_arquitecturas_bank.csv'")

# Gráfico comparativo
results_df.plot(
    x='architecture',
    y=['accuracy', 'precision', 'recall', 'f1_score'],
    kind='bar',
    figsize=(10, 5),
)
plt.title('Comparacion de arquitecturas MLP - Bank Marketing')
plt.xlabel('Arquitectura')
plt.ylabel('Metrica')
plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.legend(loc='lower right')
plt.tight_layout()
plt.savefig('comparacion_arquitecturas_bank.png', dpi=100)
print("[OK] Grafico guardado como 'comparacion_arquitecturas_bank.png'")
plt.close()

# 10. Guardar el modelo
print("\n[10] Guardando modelo...")
joblib.dump(pipeline, 'mlp_bank_marketing_model.joblib')
print('[OK] Modelo guardado como mlp_bank_marketing_model.joblib')

print("\n" + "=" * 60)
print("LABORATORIO COMPLETADO EXITOSAMENTE")
print("=" * 60)
print("\nArchivos generados:")
print("- matriz_confusion_bank.png")
print("- curva_perdida_bank.png")
print("- comparacion_arquitecturas_bank.png")
print("- comparacion_arquitecturas_bank.csv")
print("- mlp_bank_marketing_model.joblib")
