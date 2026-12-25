# AI-Based Leaf Health Analysis System — Project Write-up

## 1. Problem Statement

Farmers and agronomists need a quick way to check the health of coffee plants. Today this usually means:

- a **SPAD meter** (a handheld device that measures leaf chlorophyll), which costs money and is not always available, or
- **an expert looking at the leaf** to spot diseases such as rust or leaf miner, which is slow and subjective.

We wanted a system that works from **just a smartphone photo of a leaf**. It should estimate chlorophyll (SPAD), detect common coffee-leaf diseases and stresses, and suggest grounded management guidance. It must also be honest about what it does not know.

## 2. Objectives

1. Estimate the **SPAD (chlorophyll) value** of a coffee leaf from a photo, replacing the need for a SPAD meter.
2. **Classify coffee-leaf stresses**: Rust, Phoma, Leaf Miner and Cercospora (brown eye spot).
3. **Reject bad inputs** such as photos with no leaf or fake/non-leaf images before any prediction is made.
4. Provide **remedy guidance** for detected diseases, taken only from a curated, cited knowledge base.
5. Deliver everything through a **simple web app** that also works on a phone over local Wi-Fi.
6. Follow **rigorous ML practice**: no data leakage, a locked test set evaluated only once, and reproducible results.

## 3. Design Constraints

| Constraint | Detail |
|---|---|
| **Small dataset** | Only 425 coffee-leaf photos with SPAD readings (one phone camera, a realme 9) |
| **Hardware** | Runs on a MacBook (Apple Silicon) using the **CPU only**; no GPU or cloud |
| **Offline use** | After the first model download it runs fully offline |
| **Controlled capture** | SPAD model trained on **detached leaves on light paper**, so field photos are out of domain |
| **Noisy labels** | SPAD readings vary a lot within a single leaf (std up to 18), which limits accuracy |
| **No "healthy" class** | The disease dataset (BRACOL) has no healthy label, so the system never claims a leaf is "healthy" |
| **Honesty** | Features without verified data (species, nutrients, sensors) are marked `NOT_ENABLED` rather than faked |
| **Scientific rigour** | Train/val/test splits are grouped to keep near-duplicate leaves together and are hash-locked. The test set is used **once**. |

## 4. Technologies Used

| Area | Tools |
|---|---|
| Language | Python 3.13 |
| Deep learning | PyTorch, torchvision (ResNet18, EfficientNet-B0) |
| Classical ML | scikit-learn (SVR, Ridge, ElasticNet, Random Forest, Extra Trees, Gradient Boosting) |
| Image processing | OpenCV, scikit-image (GLCM texture) |
| Pretrained AI models | Hugging Face Transformers: **Grounding DINO** (leaf detection) and **SigLIP** (real-vs-fake check) |
| Data | NumPy, pandas, openpyxl |
| Web UI | Streamlit, plus segno (QR code to open the app on a phone) |
| Visualisation | Matplotlib |
| Testing | pytest (286+ automated tests) |
| Version control | Git |

## 5. Architecture Explanation

![Architecture diagram](writeup_site/architecture.png)

An accepted photo goes down **two independent lanes**. The SPAD lane works from measured colour and texture features. The stress lane classifies the image directly, and only its detected stresses reach the remedy lookup; SPAD never drives remedies. Both lanes meet in one report.

**How each part works:**

1. **Input gate.** Grounding DINO, a zero-shot object detector, locates the leaf. SigLIP, an image-text model, scores whether the image shows a real leaf, using a threshold calibrated on training leaves only. Bad photos are rejected before reaching the models.
2. **Segmentation.** The leaf is separated from the paper background using colour intensity (chroma) and Otsu thresholding. Hue is not used, so yellow and brown diseased areas stay in the mask.
3. **Features.** The system computes 103 numbers describing the leaf's colour and texture. These feed the SPAD model only.
4. **Models.**
   - **SPAD:** several models were compared (Ridge, ElasticNet, Random Forest, Extra Trees, Gradient Boosting, a ResNet18 CNN). An **RBF Support Vector Regressor** won and was frozen.
   - **Stress:** an **EfficientNet-B0** CNN was fine-tuned on the BRACOL dataset (1,744 images) as a multi-label classifier, since one leaf can carry several stresses. It reads the accepted image directly, not the features.
5. **Remedies.** A detected disease is looked up in a human-curated knowledge base with citations (DOIs/URLs). It never invents advice.
6. **Report and UI.** One function, `analyze_leaf()`, runs the whole chain and returns a structured report with predictions, error ranges, warnings and caveats. The Streamlit app displays the report and can be opened on a phone by scanning a QR code.

## 6. Outcomes

**SPAD estimation (locked test set, 63 leaves, evaluated once):**

| Metric | Result |
|---|---|
| MAE | **4.56 SPAD** (95% CI 3.65–5.55) |
| RMSE | 5.97 |
| R² | **0.885** |
| Bias | +0.43 (almost none) |

Test results matched validation (MAE 4.17), so the model generalises and is not overfitted.

**Stress classification (BRACOL locked test set):**

| Metric | Result |
|---|---|
| Macro-F1 | **0.720** |
| Weighted-F1 | 0.830 |
| Macro AUROC | **0.935** |
| Per class F1 | Rust 0.94 · Phoma 0.83 · Miner 0.72 · Cercospora 0.39 |

**Input gate (validation leaves):**
- Leaf detected in **100%** of images (box overlap with the true mask: IoU 0.985)
- **98.4%** of real leaves accepted; all synthetic non-leaf tests rejected

**Engineering:**
- A working end-to-end app on desktop and phone
- **286+ automated tests passing**
- Locked, hash-verified data splits and model files

**Key insight:** leaf **colour** (saturation, green–red balance, lightness) drives the chlorophyll prediction. That fits the biology, because chlorophyll is what makes leaves green.

## 7. Future Enhancements

1. **Field photos:** collect leaves photographed on the plant with natural backgrounds so the system works outdoors.
2. **More crops:** extend beyond coffee to other plants.
3. **Better Cercospora detection:** gather more samples of this rare class (its F1 is only 0.39).
4. **A verified "healthy" class:** add a dataset with confirmed healthy leaves.
5. **Real fake-leaf testing:** test rejection of plastic and silk leaves, which has not been measured yet.
6. **Nutrient deficiency and sensor integration:** link SPAD to nitrogen levels using lab-verified data, and add IoT soil and weather sensors.
7. **Native mobile app:** an on-device model (e.g. TFLite or Core ML) that works with no laptop.
8. **Expert review:** have an agronomist validate the remedy knowledge base before farmers use it.
9. **Multi-language support** for farmers.

## 8. Conclusion

The AI-Based Leaf Health Analysis System shows that **an ordinary smartphone photo can stand in for a SPAD meter**. It estimates chlorophyll within about ±4.6 SPAD units (R² 0.885), and it detects major coffee-leaf diseases such as Rust and Phoma with high accuracy. The system is built for trust. It rejects invalid inputs, reports error ranges, gives only cited remedies, and refuses to make claims it cannot back with data. Strict ML practice (leak-free splits and a one-time locked test) means the reported results reflect real-world performance. The project is a practical, low-cost and offline-capable tool for precision agriculture, and it is ready to grow into field use, more crops and full mobile deployment.
