# Titanic benchmark log

Fecha: 2026-05-01T23:27:16
Competencia: Kaggle Titanic - Machine Learning from Disaster
Métrica Kaggle: accuracy
Modelo actual: TensorFlow embeddings baseline

## Data

train.csv filas: 891
test/submission filas: 418

## Baselines locales sobre train.csv

Majority baseline:
- regla: predecir 0 para todos
- accuracy train: 0.616162

Gender baseline:
- regla: female -> 1, male -> 0
- accuracy train: 0.786756

## Modelo TensorFlow actual

Validación local:
- accuracy: 0.8146067261695862
- auc: 0.9013368487358093
- loss: 0.42427319288253784

Arquitectura:
- numéricas escaladas
- categóricas con embeddings
- Dense(64) + BatchNorm + Dropout
- Dense(32) + BatchNorm + Dropout
- Dense(1, sigmoid)

Artefactos:
- models/titanic/best_model.keras
- models/titanic/final_model.keras
- models/titanic/history.csv
- models/titanic/metrics.json

## Submission enviada

Archivo:
- data/titanic/submission.csv

Mensaje:
- tensorflow embeddings baseline

Distribución predicha:
Survived
0    263
1    155

Survival rate predicho:
- 0.370813

## Kaggle submissions snapshot

fileName        date                        description                     status                     publicScore  privateScore  
--------------  --------------------------  ------------------------------  -------------------------  -----------  ------------  
submission.csv  2026-05-02 05:10:41.677000  tensorflow embeddings baseline  SubmissionStatus.COMPLETE  0.77272                    


## Lectura

Este primer modelo ya supera majority baseline y queda cerca/sobre gender baseline en validación local.
No declarar mejora real hasta registrar publicScore Kaggle.
Siguiente paso: comparar publicScore contra gender_submission.csv y entrenar varias semillas.
