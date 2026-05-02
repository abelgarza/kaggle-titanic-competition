# kaggle-titanic-competition | Kaggle Competitions: Titanic - Machine Learning from Disaster

## Benchmark summary

| Benchmark | Método | Resultado |
|---|---|---:|
| Majority baseline | predecir `0` para todos | `0.616162` accuracy train |
| Gender baseline | `female → 1`, `male → 0` | `0.786756` accuracy train |
| TensorFlow embeddings | embeddings categóricos + MLP | `0.814607` val accuracy |
| TensorFlow embeddings | embeddings categóricos + MLP | `0.901337` val AUC |
| TensorFlow embeddings | Kaggle public leaderboard | `0.77272` publicScore |

Submission:

```text
file: data/titanic/submission.csv
description: tensorflow embeddings baseline
status: COMPLETE
publicScore: 0.77272
```

Distribución predicha:

```text
0    263
1    155
survival rate: 0.370813
```
