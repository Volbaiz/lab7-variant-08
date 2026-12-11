import numpy as np
import matplotlib.pyplot as plt
import time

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
    N = x.size
    if N <= 1:
        return x.astype(np.complex128)

    even = fft_recursive(x[::2])
    odd = fft_recursive(x[1::2])

    factor = np.exp(-2j * np.pi * np.arange(N // 2) / N) * odd
    return np.concatenate([even + factor, even - factor])

# Генеруємо сигнал і додаємо шум
N = 256
T = 1.0
fs = N / T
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

# Пряме та обернене перетворння Фур'є
X = dft_matrix(x)

amplitudes = (2 / N) * np.abs(X)
amplitudes[0] = np.abs(X[0]) / N

# ШПФ чек + тест швидкості
X_fft = fft_recursive(x)
X_numpy = np.fft.fft(x)

match_dft = np.allclose(X, X_numpy)
match_fft = np.allclose(X_fft, X_numpy)

x_bench = rng.normal(size=1024)

t_start = time.perf_counter()
dft_matrix(x_bench)
time_dft_ms = (time.perf_counter() - t_start) * 1000

t_start = time.perf_counter()
fft_recursive(x_bench)
time_fft_ms = (time.perf_counter() - t_start) * 1000

speedup = time_dft_ms / time_fft_ms

# знаходимо найменшу кількість хвиль, ззі 128, що методом квадратичних наближень похибка була не більша за 0.28)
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

x_m1 = idft_approx(X, M1)
x_m2 = idft_approx(X, M2)
x_mopt = idft_approx(X, M_opt)


print(f"Оптимальна кількість гармонік M_opt = {M_opt} (RMSE = {rmse_values[M_opt - 1]:.4f} А)")

# візуалізація результатів у Matplotlib
fig, ax = plt.subplot_mosaic(
    [
        ["time", "time"],
        ["spec", "rmse"],
        ["spec", "hist"],
    ],
    layout="constrained",
)

fig.suptitle(
    "Спектральний аналіз струму нелінійного споживача (вар 8)",
    fontsize=13,
    fontweight="bold",
)

# Верхній графік: осцилограма сигналів
ax["time"].scatter(t, x, s=14, color="gray", alpha=0.55, label="Виміри датчика (з шумом)")
ax["time"].plot(
    t, x_m1, linestyle="--", color="crimson", linewidth=1.4,
    label=f"M₁ = {M1} (RMSE = {rmse_values[M1 - 1]:.2f} А)",
)
ax["time"].plot(
    t, x_m2, linestyle="-.", color="darkorange", linewidth=1.5,
    label=f"M₂ = {M2} (RMSE = {rmse_values[M2 - 1]:.2f} А)",
)
ax["time"].plot(
    t, x_mopt, linestyle="-", color="tab:blue", linewidth=2.0,
    label=f"M_opt = {M_opt} (RMSE = {rmse_values[M_opt - 1]:.2f} А)",
)
ax["time"].set_title("Часова область: виміряний сигнал та апроксимація рядом Фур'є")
ax["time"].set_xlabel("Час t, с")
ax["time"].set_ylabel("Струм I, А")
ax["time"].legend(loc="upper right", ncol=2)

# Нижній лівий графік: амплітудний спектр
freqs = np.arange(N // 2 + 1) * (fs / N)
ax["spec"].bar(
    freqs, amplitudes[: N // 2 + 1], width=0.8, color="teal", edgecolor="black", linewidth=0.5
)
ax["spec"].set_xlim(0, fs / 2)
ax["spec"].set_title("Амплітудний спектр сигналу (0–128 Гц)")
ax["spec"].set_xlabel("Частота f, Гц")
ax["spec"].set_ylabel("Амплітуда A, А")

ax["spec"].annotate(
    f"f₁ = 5 Гц\n(A = {amplitudes[5]:.2f} А)",
    xy=(5, amplitudes[5]),
    xytext=(24, amplitudes[5] * 0.9),
    arrowprops=dict(arrowstyle="->", color="black", lw=1.2),
    fontweight="bold",
)

bench_text = (
    f"Верифікація та швидкодія (N = 1024):\n"
    f"• Збіг ДПФ з np.fft.fft: {match_dft}\n"
    f"• Збіг ШПФ з np.fft.fft: {match_fft}\n"
    f"• Час ДПФ: {time_dft_ms:.1f} мс | ШПФ: {time_fft_ms:.1f} мс\n"
    f"• Прискорення ШПФ: {speedup:.1f}×"
)
ax["spec"].text(
    0.97, 0.95, bench_text,
    transform=ax["spec"].transAxes,
    va="top", ha="right",
    fontsize=9,
    bbox=dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor="gray", alpha=0.9),
)

# Нижній правий верхній графік: помилка RMSE(M)
ax["rmse"].plot(M_values, rmse_values, color="tab:blue", linewidth=1.8, label="RMSE(M)")
ax["rmse"].axhline(
    RMSE_MAX, color="crimson", linestyle="--", linewidth=1.3, label=f"Поріг ({RMSE_MAX} А)"
)
ax["rmse"].scatter([M_opt], [rmse_values[M_opt - 1]], color="crimson", zorder=5)
ax["rmse"].set_yscale("log")
ax["rmse"].set_title("Похибка апроксимації залежно від кількості гармонік")
ax["rmse"].set_xlabel("Кількість гармонік M")
ax["rmse"].set_ylabel("RMSE, А (log)")
ax["rmse"].legend(loc="lower left")

ax["rmse"].annotate(
    f"M_opt = {M_opt}\n(RMSE = {rmse_values[M_opt - 1]:.4f} А)",
    xy=(M_opt, rmse_values[M_opt - 1]),
    xytext=(M_opt + 18, rmse_values[M_opt - 1] * 0.03),
    arrowprops=dict(arrowstyle="->", color="crimson", lw=1.2),
    color="crimson",
    fontweight="bold",
    bbox=dict(boxstyle="round,pad=0.3", facecolor="mistyrose", edgecolor="crimson", alpha=0.8),
)

# Нижній правий нижній графік: гістограма залишків nt cfvt oj перевірка на білий шум
residuals = x - x_mopt
ax["hist"].hist(
    residuals, bins=18, density=True, color="skyblue", edgecolor="white", label="Залишки e"
)

sigma_e = np.std(residuals)
e_grid = np.linspace(residuals.min(), residuals.max(), 200)
norm_curve = (1 / (sigma_e * np.sqrt(2 * np.pi))) * np.exp(-0.5 * (e_grid / sigma_e) ** 2)
ax["hist"].plot(
    e_grid, norm_curve, color="crimson", linewidth=2.0, label=f"N(0, {sigma_e:.2f}²)"
)

ax["hist"].set_title(f"Розподіл залишків при M_opt = {M_opt}")
ax["hist"].set_xlabel("Залишок e, А")
ax["hist"].set_ylabel("Щільність")
ax["hist"].legend(loc="upper right")

# Зберігаємо у файл до виклику plt.show
fig.savefig("fourier_analysis_report.png", dpi=300, bbox_inches="tight")
plt.show()