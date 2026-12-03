
# Student Performance Prediction System

## Project Overview
The Student Performance Prediction System is a Machine Learning-based application that predicts students' expected final academic scores using factors such as attendance, daily study hours, previous academic scores, and previous semester scores.

The project uses Python, Scikit-learn, Pandas, and Streamlit to analyse student data, train prediction models, and display results through an interactive web application.

## Objectives
- Analyse student academic performance.
- Understand the relationship between attendance, study hours, and academic scores.
- Predict expected student performance using Machine Learning.
- Compare Linear Regression and Random Forest models.
- Provide an interactive prediction dashboard.

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Joblib

## Machine Learning Algorithms
1. Linear Regression
2. Random Forest Regressor

## Dataset Features
- Attendance
- Daily Study Hours
- Previous Academic Score
- Previous Semester Score

Target Variable: Final Performance Score

Note: The current dataset contains 30 synthetic sample student records for project development and testing. It does not contain real student records.

## Model Evaluation

Initial evaluation on a single train-test split:

| Model | R2 Score | MAE | RMSE |
|---|---:|---:|---:|
| Linear Regression | 0.9934 | 0.4982 | 0.6834 |
| Random Forest | 0.9860 | 0.7800 | 0.9991 |

These are preliminary results from a small synthetic dataset, not validated real-world performance.

## Project Structure

```text
Student-Performance-Prediction/
│
├── dataset/
│   └── student_data.csv
│
├── models/
│   ├── linear_regression_model.pkl
│   └── random_forest_model.pkl
│
├── notebooks/
│
├── app.py
├── data_analysis.py
├── train_model.py
├── requirements.txt
└── README.md
```

## How to Run the Project

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the project folder

```bash
cd Student-Performance-Prediction
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment (Windows)

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Train the models

```bash
python train_model.py
```

### 7. Run the application

```bash
streamlit run app.py
```

## Future Improvements
- Use a larger real-world dataset with appropriate permissions.
- Improve model validation and performance.
- Add more student-related features.
- Include visual analytics and performance reports.
- Deploy the application online.

## Author
Eshwari More
