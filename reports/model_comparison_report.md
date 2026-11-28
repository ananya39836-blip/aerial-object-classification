# Aerial Object Classification & Detection — Model Comparison Report

## 1. Classification Model Comparison (Held-Out Test Set: 215 Images)

| Model | Total Params | Train Time (s) | Val Best F1 | Test Accuracy | Test Precision | Test Recall | Test F1 | Latency (ms/img) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mobilenet_v2` | 2,226,434 | 1163.2 | 0.9706 | **0.9814** | 0.9824 | 0.9799 | **0.9811** | 61.44 |
| `efficientnet_b0` | 4,010,110 | 1077.2 | 0.9705 | **0.9767** | 0.9759 | 0.9770 | **0.9764** | 69.65 |
| `custom_cnn` | 422,306 | 3000.4 | 0.8099 | **0.8419** | 0.8430 | 0.8346 | **0.8376** | 42.42 |

**Selected Best Classification Model for Deployment:** `mobilenet_v2` (Test Accuracy = `98.14%`, Test Macro F1 = `0.9811`).

## 2. Per-Model Classification Reports

### `mobilenet_v2`
```text
precision    recall  f1-score   support

        bird     0.9756    0.9917    0.9836       121
       drone     0.9891    0.9681    0.9785        94

    accuracy                         0.9814       215
   macro avg     0.9824    0.9799    0.9811       215
weighted avg     0.9815    0.9814    0.9814       215
```

### `efficientnet_b0`
```text
precision    recall  f1-score   support

        bird     0.9833    0.9752    0.9793       121
       drone     0.9684    0.9787    0.9735        94

    accuracy                         0.9767       215
   macro avg     0.9759    0.9770    0.9764       215
weighted avg     0.9768    0.9767    0.9768       215
```

### `custom_cnn`
```text
precision    recall  f1-score   support

        bird     0.8372    0.8926    0.8640       121
       drone     0.8488    0.7766    0.8111        94

    accuracy                         0.8419       215
   macro avg     0.8430    0.8346    0.8376       215
weighted avg     0.8423    0.8419    0.8409       215
```
