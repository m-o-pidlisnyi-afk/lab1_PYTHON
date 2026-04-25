import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# =========================
# 1. Завантаження даних
# =========================
df = pd.read_csv("students.csv", sep=';')

# =========================
# 2. Ознайомлення з даними
# =========================
print("Перші 5 рядків:")
print(df.head())

print("\nРозмір таблиці:")
print(df.shape)

print("\nСписок стовпців:")
print(df.columns)

print("\nТипи даних:")
print(df.dtypes)

# =========================
# 3. Пропущені значення
# =========================
print("\nПропущені значення:")
print(df.isnull().sum())

# =========================
# 4. Описова статистика
# =========================
print("\nСтатистика:")
print(df.describe())

# =========================
# 5. Обробка даних
# =========================
# Заповнюємо пропуски середнім
df.fillna(df.mean(numeric_only=True), inplace=True)

# =========================
# 6. Візуалізації
# =========================

# --- Гістограма ---
plt.figure(figsize=(8,5))
sns.histplot(df.select_dtypes(include=["number"]).iloc[:,0], bins=10, kde=True)
plt.title("Гістограма першої числової ознаки")
plt.show()

# --- Діаграма розсіювання ---
numeric_df = df.select_dtypes(include=["number"])

if len(numeric_df.columns) >= 2:
    plt.figure(figsize=(8,5))
    sns.scatterplot(x=numeric_df.iloc[:,0], y=numeric_df.iloc[:,1])
    plt.title("Діаграма розсіювання")
    plt.show()

# --- Boxplot ---
plt.figure(figsize=(8,5))
sns.boxplot(y=numeric_df.iloc[:,0])
plt.title("Boxplot")
plt.show()

# --- Heatmap ---
plt.figure(figsize=(8,5))
sns.heatmap(numeric_df.corr(), annot=True)
plt.title("Кореляція")
plt.show()