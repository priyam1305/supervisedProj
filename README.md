# MediScan AI - Image-Matching Disease Prediction (INT395 Supervised Learning)

Upgrade of VectoVision. Upload **two scans** -> the app tells you whether each patient shows
**pneumonia / tumour / haemorrhage / TI-RADS grade** and how **similar the two scans are**.

## Pipeline
scan -> ResNet50 (2048-d deep features) -> StandardScaler -> PCA -> best supervised model
(Logistic Regression, kNN, Decision Tree, SVM, Naive Bayes, Random Forest, Gradient Boosting,
Stacking - chosen by stratified K-fold CV, tuned with Grid + Randomized search) -> probabilities.
Similarity between the two scans = cosine similarity of their feature vectors.

## Run
```bash
python -m venv venv && venv\Scripts\activate        # Windows
pip install -r requirements.txt
# copy the 4 Kaggle zips into data/
python train_model.py            # ~5-15 min on CPU; add --quick for a fast run
streamlit run app.py
```
`python train_model.py --backend classic` trains without PyTorch (lighter features, lower accuracy).

## Files
| File | Purpose |
|---|---|
| `train_model.py` | CV benchmark, tuning, test metrics, learning curve, joblib export |
| `image_match.py` | Inference engine: diagnosis, similarity, nearest cases, occlusion heat-map |
| `features.py` | ResNet50 / classic feature extractors |
| `viz3d.py` | Rotating 3-D embedding, 3-D tissue relief, gauges, charts |
| `report.py` | PDF clinical report |
| `app.py` | Doctor-style Streamlit UI |

Educational prototype - not a medical device.
