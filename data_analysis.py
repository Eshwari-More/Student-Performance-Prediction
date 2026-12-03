
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the student dataset
df = pd.read_csv("dataset/student_data.csv")

# Display basic information
print("STUDENT PERFORMANCE DATASET")
print("=" * 40)

print("\nFirst 5 Student Records:")
print(df.head())

print("\nDataset Information:")
print(df.info())

# Calculate statistical summary
print("\nStatistical Summary:")
print(df.describe())

# Calculate average values
print("\nAverage Attendance:", df["Attendance"].mean())
print("Average Study Hours:", df["Study_Hours"].mean())
print("Average Final Score:", df["Final_Performance_Score"].mean())

# Calculate correlation between numerical columns
print("\nCorrelation Matrix:")
print(df.drop(columns=["Student_ID"]).corr())

# Create a correlation heatmap
plt.figure(figsize=(10, 6))
sns.heatmap(
    df.drop(columns=["Student_ID"]).corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Student Performance Correlation Heatmap")
plt.tight_layout()
plt.savefig("correlation_heatmap.png")
plt.show()

print("\nAnalysis completed successfully!")
