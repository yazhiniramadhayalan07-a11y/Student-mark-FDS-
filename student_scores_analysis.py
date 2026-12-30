import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Step 1: Set random seed
np.random.seed(42)

# Step 2: Create dataset for 10 students
data = {
    'Maths': np.random.randint(50, 100, 10),
    'Science': np.random.randint(50, 100, 10),
    'History': np.random.randint(50, 100, 10),
    'English': np.random.randint(50, 100, 10)
}

# Step 3: Create DataFrame
df = pd.DataFrame(data)

# Step 4: Save dataset as CSV
df.to_csv("student_scores.csv", index=True)

print("Student Scores Dataset:")
print(df)

# Step 5: Load CSV into NumPy array
scores = np.loadtxt("student_scores.csv",
                    delimiter=",", skiprows=1,
                    usecols=(1, 2, 3, 4))

print("\nNumPy Array:")
print(scores)

# Step 6: Calculate correlation matrix
corr = np.corrcoef(scores.T)

print("\nCorrelation Matrix:")
print(np.round(corr, 2))

# Step 7: Plot heatmap
subjects = df.columns

plt.figure(figsize=(8, 6))

sns.heatmap(
    corr,
    annot=True,
    fmt='.2f',
    cmap='coolwarm',
    xticklabels=subjects,
    yticklabels=subjects
)

plt.title("Student Scores Correlation Heatmap")
plt.xlabel("Subjects")
plt.ylabel("Subjects")

plt.tight_layout()
plt.show()