#  Company Bankruptcy Prediction

##  Overview
This project is an end-to-end Machine Learning pipeline to predict company bankruptcy based on the **Taiwan Economic Journal dataset (1999–2009)**. 

The primary challenge of this dataset is the severe **class imbalance** (few bankrupt companies vs. many healthy ones) and the high dimensionality (**96 features**). This project demonstrates data preprocessing, synthetic minority over-sampling (SMOTE), and ensemble modeling to achieve robust predictive performance.

##  Dataset
Due to licensing and size, the dataset is not included in this repository.
You can download the dataset from Kaggle:
 [Taiwan Economic Journal Bankruptcy Data](https://www.kaggle.com/datasets/fedesoriano/company-bankruptcy-prediction)

**Instructions:**
1. Download the CSV file.
2. Rename it to `data.csv`.
3. Place it inside the `data/raw/` directory.

## 🛠 Project Structure
The project is designed with modularity and scalability in mind:
- `src/preprocessing.py`: Custom transformers for scaling and SMOTE integration.
- `src/model.py`: Model architecture (XGBoost/Random Forest).
- `main.py`: The orchestration script to run the pipeline.
- `notebooks/`: Contains EDA and detailed feature analysis.

##  Key Technical Features
* **Handling Imbalance:** Implementation of **SMOTE** (Synthetic Minority Over-sampling Technique) to ensure the model learns the minority class effectively.
* **Robust Preprocessing:** Pipelines for median imputation and standard scaling.
* **Advanced Modeling:** Utilizing **XGBoost** with `scale_pos_weight` for optimized gradient boosting.
* **Evaluation:** Focus on **Recall** and **F1-Score** rather than accuracy, as missing a bankrupt company (False Negative) is costly.

##  How to Run
1. **Clone the repository:**
   ```bash
   git clone [https://github.com/gandomam/bankruptcy-prediction.git](https://github.com/gandomam/bankruptcy-prediction.git)
   cd bankruptcy-prediction