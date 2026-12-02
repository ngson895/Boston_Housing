import random
import math
import pandas as pd
from pathlib import Path

x = ["CRIM", "ZN", "INDUS", "CHAS", "NOX", "RM", "AGE", "DIS", "RAD", "TAX", "PTRATIO", "B", "LSTAT"]
y = "MEDV"
boston_housing = Path(__file__).parent / "bostonhousing.data.csv"
doc_file = pd.read_csv(boston_housing,  sep=r"\s+", header=None, names= x + [y])
rows = doc_file[x + [y]].values.tolist()

w = [0] * 13
b = 0
lr = 0.001
epochs = 200

shuffled = rows.copy()
random.Random(42).shuffle(shuffled)
split_index = max(1, min(len(shuffled) - 1, int(0.8 * len(shuffled)))) 
train_rows = shuffled[:split_index]
test_rows = shuffled[split_index:]

x_train = pd.DataFrame([row[:13] for row in train_rows])
y_train = [row[13] for row in train_rows]

x_test = pd.DataFrame([row[:13] for row in test_rows])
y_test = [row[13] for row in test_rows]

x_mean = x_train.mean()
x_min = x_train.min()
x_max = x_train.max()
x_range = (x_max - x_min).replace(0, 1)
x_train = (x_train - x_mean) / x_range
x_test = (x_test - x_mean) / x_range
x_train = x_train.values.tolist()
x_test = x_test.values.tolist()

def predict(x, w, b):
    return sum(w[j] * x[j] for j in range(13)) + b

def compute_loss(y_hat, y):
    return (y_hat - y)**2

def compute_gradient(y_hat, y, x):
    dw = [2 * (y_hat - y) * x[j] for j in range(13)]
    db = 2 * (y_hat - y)
    return dw, db

def update_weight(w, b, dw, db, lr):
    w = [w[j] - lr * dw[j] for j in range(13)]
    b = b - lr * db
    return w, b

for i in range(epochs):

    for idx in range(len(x_train)):
        x = x_train[idx]
        y = y_train[idx]

        y_hat = predict(x, w, b)

        loss = compute_loss(y_hat, y)

        dw, db = compute_gradient(y_hat, y, x)

        w, b = update_weight(w, b, dw, db, lr)

    if i == 0 or (i + 1) % 40 == 0:
        print(f"Vòng {i + 1}: loss = {loss:.4f}", end = " | ")
        for j in range(13):
            print(f"w{j + 1}={w[j]:.4f}", end = " | ")
        print(f"b={b:.4f}")

sum_squared_error = sum((predict(x, w, b) - y)**2 for x, y in zip(x_test, y_test))
MSE = sum_squared_error / len(y_test)

RMSE = math.sqrt(MSE)

print(f"MSE  : {MSE:.4f}")
print(f"RMSE : {RMSE:.4f}")

y_mean = sum(y_test) / len(y_test)
total_variation = sum((y - y_mean)**2 for y in y_test)

if total_variation > 0:
    R2 = 1 - sum_squared_error / total_variation
    print(f"R2   : {R2:.4f}")
else:
    print("R2 không xác định")

