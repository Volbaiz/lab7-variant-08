import numpy as np
import matplotlib.pyplot as plt


# НОВЕ: Функція прямого ДПФ (взята з шаблону методички)
def dft_matrix(x):
    N = x.size
    n = np.arange(N)
    k = n.reshape((N, 1))
    W = np.exp(-2j * np.pi * k * n / N)
    return W @ x

def idft_approx(X, M):
    N = X.size
    X_trunc = np.zeros_like(X, dtype=np.complex128)

    X_trunc[0] = X[0]
    X_trunc[1 : M + 1] = X[1 : M + 1]
    X_trunc[-M:] = X[-M:]

    n = np.arange(N)
    k = n.reshape((N, 1))
    W_inv = np.exp(2j * np.pi * k * n / N)
    x_rec = (W_inv @ X_trunc) / N

    return np.real(x_rec)

# 1. Створюємо час і сигнал (це в тебе вже було)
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

# 2. НОВЕ: Розкладаємо брудний сигнал на частоти (дізнаємося рецепт)
X = dft_matrix(x)

# Переводимо страшні комплексні числа у звичайну висоту (амплітуду) хвиль
amplitudes = (2 / N) * np.abs(X)
amplitudes[0] = np.abs(X[0]) / N

# Перевіряємо, що знайшла наша машина на різних частотах
print("Висота хвилі на 5 Гц (має бути ~4.0):", round(amplitudes[5], 3))
print("Висота хвилі на 15 Гц (має бути ~1.2):", round(amplitudes[15], 3))
print("Висота хвилі на 25 Гц (має бути ~0.5):", round(amplitudes[25], 3))
print("Висота хвилі на 10 Гц (має бути ~0.0, бо її не було):", round(amplitudes[10], 3))

# 3. НОВЕ: Перевіряємо обернене ДПФ
# Якщо взяти всі гармоніки (N // 2 = 128), сигнал має зібратися 1-в-1 як був
x_full = idft_approx(X, N // 2)
print("Повне відновлення збігається з оригіналом:", np.allclose(x, x_full))

# Спробуємо зібрати сигнал лише з перших 25 гармонік (відкидаємо шум)
x_clean_25 = idft_approx(X, 25)
print("Перші 3 точки чистого x0:       ", np.round(x0[:3], 3))
print("Перші 3 точки брудного x:       ", np.round(x[:3], 3))
print("Перші 3 точки очищеного (M=25): ", np.round(x_clean_25[:3], 3))