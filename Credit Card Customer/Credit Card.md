# Credit Card Customer Segmentation

## Project Overview

This project applies **unsupervised machine learning** to group credit-card customers according to their spending, payment, balance, cash-advance, credit-limit, and tenure behaviour.

The business objective is to help a bank move away from one-size-fits-all card offers and support more relevant customer engagement, rewards, credit-limit reviews, and retention strategies.

Three clustering algorithms are implemented and compared:

- **K-Means**
- **Agglomerative Hierarchical Clustering**
- **DBSCAN**

The notebook includes exploratory data analysis, behavioural feature engineering, preprocessing, model tuning, cluster evaluation, visualisation, and business interpretation.

## Dataset

**Dataset:** Credit Card Dataset for Clustering  
**Source:** [Kaggle – Credit Card Dataset for Clustering](https://www.kaggle.com/datasets/arjunbhasin2013/ccdata)

Download `CC_GENERAL.csv` from Kaggle and place it in the project directory beside the notebook.

The dataset contains anonymised customer-level credit-card usage information. The project expects columns such as `BALANCE`, `PURCHASES`, `CASH_ADVANCE`, `CREDIT_LIMIT`, `PAYMENTS`, `MINIMUM_PAYMENTS`, and `TENURE`.

> The dataset is not included in this repository. Download it from Kaggle and comply with its terms of use.

## Project Structure

```text
creditcard-segmentation-unsupervised-learning/
│
├── CreditCardSegmentation_UnsupervisedLearning.ipynb
├── CC_GENERAL.csv                 # Download separately from Kaggle
├── cc_scaler.pkl                  # Generated after running the notebook
├── cc_segmentation_model.pkl      # Generated after running the notebook
├── summary_report.md
├── requirements.txt
└── README.md
```

## Methods and Workflow

### 1. Data loading and exploratory analysis

- Load and inspect the dataset using shape, information, and sample records.
- Remove `CUST_ID` from the modelling features because it is an identifier.
- Check missing values and duplicate rows.
- Impute missing `CREDIT_LIMIT` and `MINIMUM_PAYMENTS` values using their column medians.
- Explore distributions, tenure, correlations, purchase utilisation, cash advances, and purchase concentration.

### 2. Behavioural feature engineering

The notebook creates these customer-level features:

| Feature | Description |
|---|---|
| `Monthly_Avg_Purchase` | `PURCHASES / TENURE` |
| `Monthly_Avg_Cash_Advance` | `CASH_ADVANCE / TENURE` |
| `Limit_Usage` | `BALANCE / CREDIT_LIMIT` |
| `Payment_to_Minpayment_Ratio` | `PAYMENTS / (MINIMUM_PAYMENTS + 1)` |

Division-by-zero and missing-value cases are handled during preprocessing.

### 3. Preprocessing

- Inspect outliers using boxplots.
- Cap upper outliers in selected monetary columns using the `Q3 + 3 × IQR` rule.
- Apply `log1p` transformation to eligible non-negative monetary/count features.
- Standardize modelling features using `StandardScaler`.
- Run PCA as an optional dimensionality-reduction analysis.

Scaling is performed before clustering because the algorithms use distances between observations.

### 4. Clustering algorithms

**K-Means**
- Evaluate `k` values from 2 to 10.
- Use the elbow curve and silhouette scores to help select the number of clusters.
- Fit the final model and profile the resulting customer groups.

**Agglomerative Hierarchical Clustering**
- Plot a Ward-linkage dendrogram.
- Compare Ward, complete, and average linkage methods.
- Compare the resulting groups with K-Means.

**DBSCAN**
- Use a k-nearest-neighbour distance plot to guide epsilon selection.
- Test combinations of epsilon and `min_samples`.
- Identify dense customer groups and noise observations (label `-1`).

### 5. Evaluation and interpretation

The models are compared using:

- **Silhouette Score:** higher is generally better.
- **Davies-Bouldin Index:** lower is generally better.
- **Calinski-Harabasz Index:** higher is generally better.
- **Noise percentage:** reported for DBSCAN.

Cluster profiles and plots are used to interpret customer behaviour. Persona labels in the notebook are initial rule-based descriptions and should be checked against the actual cluster profiles before business use.

## Example Customer Personas and Possible Actions

The following are example interpretations, not guaranteed results. Final persona names and actions should be based on the cluster profiles produced by running the notebook.

| Example persona | Behaviour to look for | Possible business action |
|---|---|---|
| Premium Revolvers | Relatively high balances and credit limits | Review suitability for balance-transfer or EMI offers |
| Active Transactors | Higher purchase activity and regular payments | Offer relevant spend-based rewards |
| Cash-Advance Reliant | Cash advances are high relative to purchases | Provide repayment support and suitable alternatives |
| Low-Engagement / Dormant | Low balance and purchase activity | Consider a targeted reactivation campaign |
| Everyday Cardholders | Moderate, regular card usage | Offer relevant category-based rewards |

Customer segmentation should support responsible marketing and service decisions. It should not be used as the sole basis for credit approval, credit-limit changes, or risk decisions.

## Installation

Python 3 is recommended. Create and activate a virtual environment if desired, then install the required packages:

```bash
pip install -r requirements.txt
```

## How to Run

1. Clone or download this repository.
2. Download `CC_GENERAL.csv` from the Kaggle dataset page.
3. Place `CC_GENERAL.csv` in the same folder as the notebook.
4. Install the dependencies listed in `requirements.txt`.
5. Open `CreditCardSegmentation_UnsupervisedLearning.ipynb` in Jupyter Notebook, JupyterLab, or Google Colab.
6. Run the notebook cells from top to bottom.
7. Review the generated plots, metrics, cluster profiles, and interpretations.
8. After the model-saving cell runs, the notebook creates `cc_scaler.pkl` and `cc_segmentation_model.pkl`.

The notebook's numeric findings depend on the dataset and selected model parameters. Run it before reporting final cluster counts, metric values, or business conclusions.

## Saved Models

After successful execution, the notebook saves:

- `cc_scaler.pkl` — fitted `StandardScaler`.
- `cc_segmentation_model.pkl` — fitted K-Means model used as the prediction baseline.

The notebook also includes a `predict_segment()` example for preparing a new customer record and predicting its K-Means cluster and persona. New records must use the same input definitions and preprocessing as the training data.

## Technologies Used

- Python
- pandas
- NumPy
- Matplotlib
- Seaborn
- scikit-learn
- SciPy
- Plotly
- joblib
- Jupyter Notebook

## Video Demonstration

**Video link:** [Add your Google Drive or unlisted YouTube link here]

The practical exam requires a 5–10 minute recording showing the presenter and the notebook/screen, with an explanation of the analysis, clustering choices, plots, and business interpretation.

## Author

**Name:** [Your Name]  
**Course / Institute:** [Your Course or Institute]  
**Project:** Credit Card Customer Segmentation — Unsupervised Learning (Set C)


