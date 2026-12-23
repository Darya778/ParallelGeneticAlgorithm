"""
Вариант 14. Островный генетический алгоритм с централизованной миграцией.
Функция Розенброка, двухточечное скрещивание, CPU multiprocessing.

ВНИМАНИЕ: p в этой программе = число островов, НЕ CUDA threads per block.
"""

import os
import time
import csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import matplotlib.pyplot as plt


# ПАРАМЕТРЫ
N, POP_SIZE, TMAX, DT = 1000, 4096, 10_000, 100
P_VALUES = [16, 32, 64, 128, 256]
WORKER_VALUES = [1, 2, 4, 6, 8, 12]
DT_VALUES = [50, 100, 200, 500]
MFRAC_VALUES = [0.10, 0.25, 0.50, 0.75]

LOW, HIGH = -100.0, 100.0
MFRAC = 0.25
SEED = 42
MAX_WORKERS = min(12, os.cpu_count() or 1)
REPEATS = 1
RUN_WORKER_EXPERIMENT = True
RUN_MIGRATION_EXPERIMENTS = True
OUT = Path("results")
OUT.mkdir(exist_ok=True)


# ФУНКЦИЯ
def rosenbrock(pop):
    x = np.asarray(pop, dtype=np.float64)
    if x.ndim == 1:
        return np.sum(100 * (x[:-1]**2 - x[1:])**2 + (x[:-1] - 1)**2)
    return np.sum(100 * (x[:, :-1]**2 - x[:, 1:])**2
                  + (x[:, :-1] - 1)**2, axis=1)


# ОПЕРАТОРЫ ГА
def tournament(pop, fit, rng, k=3):
    idx = rng.integers(0, len(pop), size=(len(pop), k))
    winners = idx[np.arange(len(pop)), np.argmin(fit[idx], axis=1)]
    return pop[winners].copy()


def crossover_two_point(parents, rng):
    """Двухточечное скрещивание соседних пар."""
    children = parents.copy()
    pairs = len(children) // 2
    if children.shape[1] < 3:
        return children

    cuts = np.sort(rng.integers(1, children.shape[1], size=(pairs, 2)), axis=1)
    same = cuts[:, 0] == cuts[:, 1]
    while np.any(same):
        cuts[same] = np.sort(
            rng.integers(1, children.shape[1], size=(same.sum(), 2)), axis=1
        )
        same = cuts[:, 0] == cuts[:, 1]

    # Маска отрезка для каждой пары; обмен выполняется векторно.
    gene = np.arange(children.shape[1])[None, :]
    mask = (gene >= cuts[:, 0, None]) & (gene < cuts[:, 1, None])
    a = children[0:2*pairs:2].copy()
    b = children[1:2*pairs:2].copy()
    children[0:2*pairs:2] = np.where(mask, b, a)
    children[1:2*pairs:2] = np.where(mask, a, b)
    return children


def mutate(pop, generation, rng):
    sigma = 10.0 + (0.1 - 10.0) * (generation / TMAX)
    mask = rng.random(pop.shape) < (1.0 / pop.shape[1])
    pop = pop.copy()
    pop += mask * rng.normal(0.0, sigma, size=pop.shape)
    np.clip(pop, LOW, HIGH, out=pop)
    return pop


def evolve_task(args):
    """Один остров эволюционирует заданное число поколений."""
    island_id, pop, first_gen, count, seed = args
    rng = np.random.default_rng(seed)
    pop = pop.copy()
    fit = rosenbrock(pop)
    best_hist = np.empty(count)
    mean_hist = np.empty(count)

    for j in range(count):
        gen = first_gen + j
        elite_i = np.argmin(fit)
        elite = pop[elite_i].copy()
        elite_fit = fit[elite_i]

        offspring = crossover_two_point(tournament(pop, fit, rng), rng)
        offspring = mutate(offspring, gen + 1, rng)
        new_fit = rosenbrock(offspring)

        worst = np.argmax(new_fit)
        offspring[worst] = elite
        new_fit[worst] = elite_fit
        pop, fit = offspring, new_fit

        best_hist[j] = np.min(fit)
        mean_hist[j] = np.mean(fit)

    return island_id, pop, fit, best_hist, mean_hist


# МИГРАЦИЯ
def centralized_migration(pops, fits, fraction, rng):
    """
    Каждый остров передаёт лучших особей в центральный пул.
    Центральный узел выбирает лучших из общего пула, перемешивает
    и раздаёт мигрантов островам; ими заменяются худшие особи.
    """
    p = len(pops)
    m = max(1, int(len(pops[0]) * fraction))
    genomes = []
    values = []

    for pop, fit in zip(pops, fits):
        ids = np.argsort(fit)[:m]
        genomes.append(pop[ids].copy())
        values.append(fit[ids].copy())

    genomes = np.concatenate(genomes)
    values = np.concatenate(values)
    chosen = np.argsort(values)[:p*m]
    genomes, values = genomes[chosen], values[chosen]

    order = rng.permutation(p*m)
    genomes, values = genomes[order], values[order]

    new_pops = [x.copy() for x in pops]
    new_fits = [x.copy() for x in fits]
    for i in range(p):
        incoming = genomes[i*m:(i+1)*m]
        incoming_fit = values[i*m:(i+1)*m]
        worst = np.argsort(new_fits[i])[-m:]
        new_pops[i][worst] = incoming
        new_fits[i][worst] = incoming_fit
    return new_pops, new_fits


# ЗАПУСК МОДЕЛИ
def run_model(p, workers, dt, fraction, seed, history=True):
    if POP_SIZE % p:
        raise ValueError(f"POP_SIZE={POP_SIZE} не делится на p={p}")
    island_size = POP_SIZE // p
    rng = np.random.default_rng(seed)
    initial = rng.uniform(LOW, HIGH, (POP_SIZE, N))
    pops = [initial[i*island_size:(i+1)*island_size].copy() for i in range(p)]
    fits = [rosenbrock(x) for x in pops]
    best_all, mean_all = [], []
    workers = max(1, min(int(workers), p, MAX_WORKERS))

    print(f"\nОстровов: {p}; процессов: {workers}; особей/остров: {island_size}; "
          f"dt={dt}; mfrac={fraction}")
    start = time.perf_counter()

    with ProcessPoolExecutor(max_workers=workers) as pool:
        generation = 0
        while generation < TMAX:
            chunk = min(dt, TMAX - generation)
            tasks = []
            for i in range(p):
                task_seed = (seed * 1_000_003 + i * 97_409
                             + generation * 13) % (2**32 - 1)
                tasks.append((i, pops[i], generation, chunk, task_seed))

            results = list(pool.map(evolve_task, tasks))
            results.sort(key=lambda z: z[0])
            for i, pop, fit, _, _ in results:
                pops[i], fits[i] = pop, fit

            best_chunk = np.min(np.stack([z[3] for z in results]), axis=0)
            mean_chunk = np.mean(np.stack([z[4] for z in results]), axis=0)
            best_all.extend(best_chunk.tolist())
            mean_all.extend(mean_chunk.tolist())

            generation += chunk
            if generation < TMAX:
                pops, fits = centralized_migration(pops, fits, fraction, rng)

            print(f"p={p} | поколение {generation}/{TMAX} | "
                  f"best={min(float(f.min()) for f in fits):.6e}")

    elapsed = time.perf_counter() - start
    result = {
        "islands": p, "workers": workers, "dt": dt, "mfrac": fraction,
        "time_sec": elapsed,
        "best": min(float(f.min()) for f in fits),
        "mean": float(np.mean(np.concatenate(fits)))
    }
    if history:
        return result, np.asarray(best_all), np.asarray(mean_all)
    return result


# ВЫВОД РЕЗУЛЬТАТОВ
def write_csv(name, rows):
    if not rows:
        return
    with (OUT / name).open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_convergence(histories):
    for index, (filename, title, value_index, ylabel) in enumerate([
        ("convergence_best.png", "Лучшее значение", 1,
         "Лучшее значение функции Розенброка"),
        ("convergence_mean.png", "Среднее значение", 2,
         "Среднее значение функции Розенброка")
    ]):
        plt.figure(figsize=(10, 6))
        for item in histories:
            plt.plot(item[0], label=f"p={item[1]} островов")
        # item structure is (history, p); plot corrected below
        plt.close()

    plt.figure(figsize=(10, 6))
    for p, best, mean in histories:
        plt.plot(best, label=f"p={p}")
    plt.yscale("log")
    plt.xlabel("Поколение")
    plt.ylabel("Лучшее значение функции Розенброка")
    plt.title("График сходимости — лучшее значение")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / "convergence_best.png", dpi=180)
    plt.close()

    plt.figure(figsize=(10, 6))
    for p, best, mean in histories:
        plt.plot(mean, label=f"p={p}")
    plt.yscale("log")
    plt.xlabel("Поколение")
    plt.ylabel("Среднее значение функции Розенброка")
    plt.title("График сходимости — среднее значение")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / "convergence_mean.png", dpi=180)
    plt.close()


def plot_xy(rows, xkey, xlabel, filename, ylabel, ykey):
    plt.figure(figsize=(9, 5))
    plt.plot([r[xkey] for r in rows], [r[ykey] for r in rows], marker="o")
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(f"{ylabel} от {xlabel}")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT / filename, dpi=180)
    plt.close()


# ОСНОВНОЙ ЭКСПЕРИМЕНТ
def main_experiment():
    rows, histories = [], []
    for p in P_VALUES:
        repeats = []
        last_best = last_mean = None
        for rep in range(REPEATS):
            result, best, mean = run_model(
                p, min(MAX_WORKERS, p), DT, MFRAC,
                SEED + p*100 + rep, history=True
            )
            repeats.append(result)
            last_best, last_mean = best, mean

        rows.append({
            "p_islands": p,
            "workers": min(MAX_WORKERS, p),
            "population": POP_SIZE, "genome_length": N,
            "generations": TMAX, "dt": DT, "mfrac": MFRAC,
            "time_sec": float(np.mean([x["time_sec"] for x in repeats])),
            "best": float(np.mean([x["best"] for x in repeats])),
            "mean": float(np.mean([x["mean"] for x in repeats]))
        })
        histories.append((p, last_best, last_mean))

    write_csv("main_results.csv", rows)
    save_convergence(histories)
    plot_xy(rows, "p_islands", "Число островов p", "time_vs_p.png",
            "Время выполнения, с", "time_sec")
    return rows


# МАСШТАБИРОВАНИЕ ПО ПРОЦЕССАМ
def worker_experiment():
    rows = []
    fixed_p = 16
    for workers in WORKER_VALUES:
        runs = [
            run_model(fixed_p, workers, DT, MFRAC,
                      SEED + fixed_p*100 + rep, history=False)
            for rep in range(REPEATS)
        ]
        rows.append({
            "islands": fixed_p, "workers": workers,
            "time_sec": float(np.mean([r["time_sec"] for r in runs])),
            "best": float(np.mean([r["best"] for r in runs]))
        })

    baseline = next(r["time_sec"] for r in rows if r["workers"] == 1)
    for r in rows:
        r["speedup"] = baseline / r["time_sec"]
        r["efficiency"] = r["speedup"] / r["workers"]

    write_csv("worker_results.csv", rows)
    plot_xy(rows, "workers", "Количество CPU-процессов",
            "time_vs_workers.png", "Время выполнения, с", "time_sec")
    return rows


# ПАРАМЕТРЫ МИГРАЦИИ
def migration_experiments():
    p = 16
    dt_rows = [
        run_model(p, min(MAX_WORKERS, p), dt, MFRAC,
                  SEED + 5000 + dt, history=False)
        for dt in DT_VALUES
    ]
    write_csv("dt_results.csv", dt_rows)
    plot_xy(dt_rows, "dt", "Интервал миграции dt",
            "time_vs_dt.png", "Время выполнения, с", "time_sec")
    plot_xy(dt_rows, "dt", "Интервал миграции dt",
            "best_vs_dt.png", "Лучшее значение функции", "best")

    frac_rows = [
        run_model(p, min(MAX_WORKERS, p), DT, frac,
                  SEED + 7000 + int(frac*1000), history=False)
        for frac in MFRAC_VALUES
    ]
    write_csv("mfrac_results.csv", frac_rows)
    plot_xy(frac_rows, "mfrac", "Доля мигрантов mfrac",
            "time_vs_mfrac.png", "Время выполнения, с", "time_sec")
    plot_xy(frac_rows, "mfrac", "Доля мигрантов mfrac",
            "best_vs_mfrac.png", "Лучшее значение функции", "best")


def main():
    print("ОСТРОВНОЙ ГЕНЕТИЧЕСКИЙ АЛГОРИТМ — ВАРИАНТ 14")
    print("Функция Розенброка; централизованная миграция")
    print(f"N={N}; population={POP_SIZE}; generations={TMAX}")
    print(f"dt={DT}; mfrac={MFRAC}; CPU={os.cpu_count()}; max_workers={MAX_WORKERS}")
    print(f"Результаты: {OUT.resolve()}")

    if POP_SIZE % max(P_VALUES) != 0:
        raise ValueError("Размер популяции должен делиться на каждое значение p.")

    print("\nОСНОВНОЙ ЭКСПЕРИМЕНТ")
    main_experiment()

    if RUN_WORKER_EXPERIMENT:
        print("\nЭКСПЕРИМЕНТ ПО ЧИСЛУ ПРОЦЕССОВ")
        worker_experiment()

    if RUN_MIGRATION_EXPERIMENTS:
        print("\nЭКСПЕРИМЕНТЫ ПО ПАРАМЕТРАМ МИГРАЦИИ")
        migration_experiments()

    print("\nГотово. Таблицы CSV и графики находятся в папке results.")


if __name__ == "__main__":
    main()
