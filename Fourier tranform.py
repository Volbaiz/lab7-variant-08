import numpy as np
import matplotlib.pyplot as plt

#Глобальні налаштування стилю звіту
plt.rcParams["figure.figsize"] = (12.5, 8.5)
plt.rcParams["font.size"] = 10
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.linestyle"] = ":"
plt.rcParams["grid.alpha"] = 0.7

def dft_matrix(x: np.ndarray) -> np.ndarray:
    """Еталон векторизованого прямого ДПФ без циклів (через Broadcasting)."""
    N = x.size
    n = np.arange(N)
    k = n.reshape((N, 1))
    W = np.exp(-2j * np.pi * k * n / N)
    return W @ x

def idft_approx(X: np.ndarray, M: int) -> np.ndarray:
    """Відновлення дійсного сигналу за першими M гармоніками."""
    N = X.size
    X_trunc = np.zeros_like(X, dtype=np.complex128)

    X_trunc[0] = X[0] # truncated - обрізаний
    X_trunc[1 : M + 1] = X[1 : M + 1]
    X_trunc[-M:] = X[-M:]

    n = np.arange(N)
    k = n.reshape((N, 1))
    W_inv = np.exp(2j * np.pi * k * n / N)
    x_rec = (W_inv @ X_trunc) / N

    return np.real(x_rec)

def fft_recursive(x: np.ndarray) -> np.ndarray:
    """Рекурсивний алгоритм ШПФ (Кулі — Тьюкі) для N = 2^p."""
    # TODO: Реалізувати базовий випадок (N <= 1) та рекурсивне розбиття на x[::2] і x[1::2]
    pass

N = 256
T = 1.0
t = np.linspace(0, T, N, endpoint=False)

x0 = (
    4.0 * np.sin(2 * np.pi * 5 * t)
    + 1.2 * np.sin(2 * np.pi * 15 * t)
    + 0.5 * np.sin(2 * np.pi * 25 * t)
)

rng = np.random.default_rng(seed=8)
noise = rng.normal(0.0, 0.25, N)
x = x0 + noise

np.savez("signal_data.npz", t=t, x=x)
data = np.load("signal_data.npz")
print("Файл зчитано правильно:", np.allclose(x, data["x"]))

# --- Крок 2: Пряме та обернене ДПФ ---
X = dft_matrix(x)

amplitudes = (2 / N) * np.abs(X)
amplitudes[0] = np.abs(X[0]) / N

print("Амплітуда на 5 Гц (має бути приблизно 4.0):", round(amplitudes[5], 3))
print("Амплітуда на 15 Гц (має бути приблизно 1.2):", round(amplitudes[15], 3))
print("Амплітуда на 25 Гц (має бути приблизно  0.5):", round(amplitudes[25], 3))
print("Амплітуда нАмплітуда 10 Гц (має бути приблизно 0.0):", round(amplitudes[10], 3))
print("\n")

x_full = idft_approx(X, N // 2)

if np.allclose(x, x_full) == True:
    print("Всьо чотко. Повний синтез збігається з оригіналом:")
else:
    print("Все погано. Повний синтез не збігається з оригіналом:")
    
x_clean_25 = idft_approx(X, 25)
print("Перші 3 точки чистого x0:       ", np.round(x0[:3], 3))
print("Перші 3 точки брудного x:       ", np.round(x[:3], 3))
print("Перші 3 точки очищеного (M=25): ", np.round(x_clean_25[:3], 3))
print("\n")

# знаходимо найменшу кількість хвиль, ззі 128, що методом квадратичних наближень похибка була не більша за 0.28) ---
M1 = 5
M2 = 15
RMSE_MAX = 0.28

M_values = np.arange(1, N // 2 + 1)
rmse_values = []

for M in M_values:
    x_rec = idft_approx(X, M)
    rmse = np.sqrt(np.mean((x - x_rec) ** 2))
    rmse_values.append(rmse)

rmse_values = np.array(rmse_values)

M_opt = None
for M, rmse in zip(M_values, rmse_values):
    if rmse <= RMSE_MAX:
        M_opt = M
        break
    else:
        M_opt = None

print(f"Похибка при M1 = {M1}:   {rmse_values[M1 - 1]:.4f} А")
print(f"Похибка при M2 = {M2}:  {rmse_values[M2 - 1]:.4f} А")
print(f"Оптимальна кількість гармонік M_opt = {M_opt} (RMSE = {rmse_values[M_opt - 1]:.4f} А)")