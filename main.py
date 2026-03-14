import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Random data
np.random.seed(0)

hours = np.random.randint(1, 10, 50)
scores = hours * 10 + np.random.randint(0, 10, 50)

# Create DataFrame
df = pd.DataFrame({
    "Hours_Studied": hours,
    "Exam_Score": scores
})

print(df.head())

# Basic statistics with NumPy
score = df["Exam_Score"].to_numpy()

print("Average Score:", np.mean(score))
print("Highest Score:", np.max(score))

# Scatter plot (Matplotlib)
plt.scatter(df["Hours_Studied"], df["Exam_Score"])
plt.xlabel("Hours Studied")
plt.ylabel("Exam Score")
plt.title("Hours Studied vs Exam Score")
plt.show()

# Regression plot (Seaborn)
sns.regplot(x="Hours_Studied", y="Exam_Score", data=df)
plt.title("Study and Score Relationship")
plt.show()

# Correlation Heatmap
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Matrix")
plt.show()
