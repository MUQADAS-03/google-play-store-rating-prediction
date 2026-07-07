# Google Play Store — Business Data Analytics Project

## Project Overview
The project analyzes the **Google Play Store Apps dataset** to understand what drives app ratings, and builds both regression and classification models to predict them. The workflow covers the full pipeline: data cleaning, missing value handling, outlier detection, exploratory data analysis, feature encoding, and model training/evaluation — comparing multiple algorithms side by side.

## Dataset Information
| Attribute | Detail |
|---|---|
| Name | Google Play Store Apps |
| Format | CSV (`googleplaystore.csv`) |
| Key Columns | App, Category, Rating, Reviews, Size, Installs, Type, Price, Content Rating, Genres, Last Updated, Current Ver, Android Ver |

> **Note: the dataset file is not included in this repository.** Download `googleplaystore.csv` (commonly available on Kaggle as "Google Play Store Apps").

## Repository Structure
```
google-playstore-bda-project/
├── Google_PlayStore_BDA_Project.ipynb
├── README.md
└── requirements.txt
```

## Environment Setup
```bash
git clone https://github.com/MUQADAS-03/google-playstore-bda-project.git
cd google-playstore-bda-project
pip install -r requirements.txt
jupyter notebook Google_PlayStore_BDA_Project.ipynb
```

## Data Cleaning & Feature Engineering
- Removed a corrupt record where `Category` was mistakenly `"1.9"` (a data entry error that also produced an invalid `Rating` above 5)
- Used `missingno` to visualize missing-value patterns across all columns before deciding how to treat them
- Split columns into numeric vs. categorical feature groups for targeted handling
- Applied `LabelEncoder` to convert categorical features (e.g. Category, Type, Content Rating) into numeric form for modeling
- Performed an 75/25 train-test split (`random_state=42`)

## Exploratory Data Analysis
- Visualized app counts by Category (Family and Game are the most represented categories)
- Compared Rating distributions across Category, Type (Free/Paid), and Content Rating using box and boxen plots
- Examined the relationship between Content Rating, Installs, and Type
- Analyzed apps with a perfect 5.0 rating specifically — found that **almost 90% of 5.0-rated apps are free**
- Plotted Installs and Reviews distributions for top-rated apps
- Built a word cloud from app-related text data for quick visual pattern spotting

## Model Training Process

**Regression** (predicting Rating as a continuous value): Linear Regression, K-Nearest Neighbors, and Random Forest Regressor were trained and compared on RMSE, MAE, and R².

**Classification** (predicting rounded Rating as a class label): Logistic Regression, K-Nearest Neighbors, and Random Forest Classifier were trained and compared on accuracy.

Both sections use the same 75/25 train-test split and the same encoded feature set, so the two approaches are directly comparable.

## Results

**Regression — Test Set**
| Model | RMSE | MAE | R² |
|---|---|---|---|
| Linear Regression | 0.483 | 0.327 | 0.037 |
| KNN | 0.510 | 0.349 | -0.072 |
| Random Forest | 0.472 | 0.314 | 0.081 |

**Classification — Accuracy (%)**
| Model | Train | Test |
|---|---|---|
| Logistic Regression | 78.96 | 76.93 |
| KNN | 80.98 | 74.52 |
| Random Forest | 100.00 | 77.22 |

## Conclusion
Rating turned out to be a hard target to predict well from the available features — even the best regression model (Random Forest) only reached an R² of 0.081 on the test set, meaning app rating isn't strongly explained by the numeric/categorical features alone (price, installs, category, etc.). The classification versions performed noticeably better in raw accuracy, but Random Forest's 100% train accuracy against 77.22% test accuracy is a clear sign of **overfitting** — it memorized the training data rather than learning generalizable patterns. Logistic Regression, despite being the simplest model, generalized the most consistently (78.96% train vs. 76.93% test), which is often a sign of a healthier bias-variance balance.

**Next steps worth exploring:** feature selection/importance analysis to identify which features actually matter, regularization or depth-limiting for Random Forest to reduce overfitting, and potentially reframing the target (e.g. rating buckets like "high/medium/low") for a more learnable classification problem.

## Author
**Muqadas Yasin**
