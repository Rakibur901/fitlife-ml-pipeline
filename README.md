# FitLife — Health & Fitness ML Classification & Clustering Pipeline

An end-to-end machine learning pipeline built for **CSE422 (Artificial Intelligence)** at BRAC University, combining exploratory data analysis, preprocessing, multi-model supervised classification, and unsupervised clustering on a 2,000-sample health and lifestyle dataset.

## Pipeline Overview
1. **Dataset & EDA:** 2,000 multi-feature records (`Age`, `Gender`, `Height_cm`, `Weight_kg`, `BMI`, `Workout_Frequency_per_Week`, `Sleep_Hours`, `Water_Intake_Liters`, `Daily_Steps`, etc.) visualized with distribution plots, correlation heatmaps, and class balance charts.
2. **Preprocessing:** Missing-value handling, label encoding, feature standardization (`StandardScaler`), and stratified 80/20 train-test split.
3. **Supervised Classification (5 Models):**
   - K-Nearest Neighbors (`KNN`)
   - Decision Tree (`max_depth=8`)
   - Logistic Regression
   - Naive Bayes
   - Multi-Layer Perceptron (`MLP`)
   - Benchmarked across Accuracy, Precision, Recall, and F1-Score.
4. **Unsupervised Learning:**
   - **K-Means Clustering** with Elbow Method (`k = 2..10`)
   - **PCA** dimensionality reduction for 2D cluster visualization.

## Tech Stack
- **Language:** Python
- **Libraries:** `scikit-learn`, `NumPy`, `Pandas`, `Matplotlib`, `Seaborn`, `Jupyter Notebook`

## Usage
Open `CSE422_FitLife_Project.ipynb` in Jupyter Notebook or Google Colab and run all cells.
