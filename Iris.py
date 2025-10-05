import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.neighbors import KNeighborsClassifier


iris_data = load_iris()

print("\nКлючі iris_data:", iris_data.keys())
print("\nОпис набору даних:\n", iris_data.DESCR[:500], "...")


iris_df = pd.DataFrame(data=iris_data.data, columns=iris_data.feature_names)
iris_df["target"] = iris_data.target
iris_df["species"] = iris_df["target"].apply(lambda x: iris_data.target_names[x])


print("\nФорма даних:", iris_df.shape)
print("\nТипи даних:\n", iris_df.dtypes)
print("\nПерші 3 рядки:\n", iris_df.head(3))


print("\nБазова статистика:\n", iris_df.describe())


print("\nКількість спостережень за видами:\n", iris_df["species"].value_counts())


plt.figure(figsize=(8, 6))
sns.boxplot(data=iris_df, orient="h")
plt.title("Boxplot для всіх ознак Ірису")
plt.show()


plt.figure(figsize=(6, 4))
sns.countplot(data=iris_df, x="species", hue="species", palette="Set2")
plt.title("Частота видів Ірису")
plt.show()


X = iris_df.iloc[:, 0:4]
y = iris_df["species"]
print("\nX shape:", X.shape)
print("y shape:", y.shape)


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
print("\nРозмір train:", X_train.shape, "Розмір test:", X_test.shape)


encoder = LabelEncoder()
iris_df["species_num"] = encoder.fit_transform(iris_df["species"])
print("\nКодування видів:\n", dict(zip(encoder.classes_, encoder.transform(encoder.classes_))))


X = iris_df.iloc[:, 0:4]
y_num = iris_df["species_num"]


X_train2, X_test2, y_train2, y_test2 = train_test_split(X, y_num, test_size=0.2, random_state=42)
print("\nTrain size:", X_train2.shape, "Test size:", X_test2.shape)


X_train_knn, X_test_knn, y_train_knn, y_test_knn = train_test_split(X, y_num, test_size=0.3, random_state=42)

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train_knn, y_train_knn)

y_pred = knn.predict(X_test_knn)

print("\nПрогноз KNN для тестового набору:")
print(y_pred)
print("\nСправжні мітки:")
print(list(y_test_knn))
