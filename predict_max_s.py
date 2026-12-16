#!/usr/bin/env python3
"""
Предсказание S-параметров решетки по обученным моделям (train_all_freqs.py) для одной конфигурации
и вывод максимального |S| по всем портам и всем частотам.

Конфигурация -- JSON:
    {"positions": [[x_мм, y_мм, угол_град], [x, y, угол], ...]}
антенны -- в том же порядке, что порты (столбцы геометрии) в обучающей выборке; углы и координаты --
в тех же единицах и с тем же отсчетом, что в файлах геометрии.

Печатается для каждой частоты максимальный взаимный |S_ij| (i != j) и, если модель предсказывает
диагональ (модель через Z), максимальный |S_ii|; в конце -- максимумы по всем частотам.
Предупреждает, если конфигурация выходит за обучающие (антенны ближе, чем в обучении, или центры вне
области обучающих расстановок).

Запуск:
    python3 predict_max_s.py config.json                          # модели из surrogate_models/
    python3 predict_max_s.py config.json models_dir -o result.json
    python3 predict_max_s.py config.json model_f0.npz model_f3.npz
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_surrogate as T  # noqa: E402

MODELS_DIR = "surrogate_models"


def model_files(paths):
    files = []
    for p in paths:
        if os.path.isdir(p):
            found = glob.glob(os.path.join(p, "model_f*.npz"))
            if not found:
                raise SystemExit(f"{p}: нет файлов model_f*.npz")
            files += found
        elif os.path.isfile(p):
            files.append(p)
        else:
            raise SystemExit(f"{p}: нет такого файла или папки")
    return files


def read_positions(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if "positions" not in data:
        raise SystemExit(f"{path}: нет ключа 'positions'")
    pos = np.asarray(data["positions"], float)
    if pos.ndim != 2 or pos.shape[1] != 3:
        raise SystemExit(f"{path}: 'positions' должен быть списком троек (x, y, угол), а не {pos.shape}")
    return pos


def check_range(M, pos):
    """Предупреждения о выходе за обучающие расстановки."""
    ex = M["extra"]
    out = []
    d = np.hypot(pos[:, None, 0] - pos[None, :, 0], pos[:, None, 1] - pos[None, :, 1])
    d[np.diag_indices(len(pos))] = np.inf
    if "train_min_dist_mm" in ex and d.min() < float(ex["train_min_dist_mm"]) - 1e-9:
        i, j = np.unravel_index(np.argmin(d), d.shape)
        out.append(f"антенны {M['labels'][i]} и {M['labels'][j]} на расстоянии {d.min():.2f} мм -- ближе, чем "
                   f"в обучении ({float(ex['train_min_dist_mm']):.2f} мм)")
    if "train_box_mm" in ex:
        x0, x1, y0, y1 = np.asarray(ex["train_box_mm"], float)
        bad = (pos[:, 0] < x0) | (pos[:, 0] > x1) | (pos[:, 1] < y0) | (pos[:, 1] > y1)
        if bad.any():
            out.append(f"центры антенн {[M['labels'][q] for q in np.flatnonzero(bad)]} вне области обучающих "
                       f"расстановок x {x0:.1f}..{x1:.1f}, y {y0:.1f}..{y1:.1f} мм")
    return out


def main():
    ap = argparse.ArgumentParser(description="Максимальный |S| решетки по всем портам и частотам")
    ap.add_argument("config", help="JSON с ключом positions")
    ap.add_argument("models", nargs="*", default=[MODELS_DIR], help="папка с model_f*.npz или файлы моделей")
    ap.add_argument("-o", "--output", help="записать результат в JSON")
    args = ap.parse_args()

    pos = read_positions(args.config)
    Ms = [T.load_model(f) for f in model_files(args.models)]
    Ms.sort(key=lambda M: M["freq_GHz"])
    warned = set()
    per_freq = []
    best_mut = best_self = None
    t0 = time.time()
    for M in Ms:
        n = len(M["labels"])
        if len(pos) != n:
            raise SystemExit(f"в конфигурации {len(pos)} антенн, а модель для {M['freq_GHz']:g} ГГц обучена на {n}")
        for w in check_range(M, pos):
            if w not in warned:
                print(f"ВНИМАНИЕ: {w}")
                warned.add(w)
        S = T.predict_configuration(M, pos)
        dB = T.DB * np.log(np.abs(S) + 1e-300)
        off = dB.copy()
        off[np.diag_indices(n)] = -np.inf
        i, j = np.unravel_index(np.argmax(off), off.shape)
        rec = {"freq_idx": M["freq_idx"], "freq_GHz": M["freq_GHz"], "max_mutual_dB": float(off[i, j]),
               "port_i": M["labels"][i], "port_j": M["labels"][j]}
        if M["zeta"] is not None:
            dd = np.diag(dB)
            q = int(np.argmax(dd))
            rec.update(max_self_dB=float(dd[q]), port=M["labels"][q])
        per_freq.append(rec)
        if best_mut is None or rec["max_mutual_dB"] > best_mut["max_mutual_dB"]:
            best_mut = rec
        if "max_self_dB" in rec and (best_self is None or rec["max_self_dB"] > best_self["max_self_dB"]):
            best_self = rec
    dt = time.time() - t0

    print(f"Конфигурация: {args.config}, антенн {len(pos)}, частот {len(Ms)}")
    print(f"{'f, ГГц':>9}  {'max |S_ij|, i != j':>20}  {'порты':>9}  {'max |S_ii|':>11}  {'порт':>5}")
    for r in per_freq:
        self_txt = f"{r['max_self_dB']:8.2f} дБ  {r['port']:>5}" if "max_self_dB" in r else f"{'-':>11}  {'':>5}"
        print(f"{r['freq_GHz']:9g}  {r['max_mutual_dB']:17.2f} дБ  {r['port_i'] + '-' + r['port_j']:>9}  {self_txt}")
    print(f"\nМаксимальный взаимный |S_ij| по всем портам и частотам: {best_mut['max_mutual_dB']:.2f} дБ "
          f"(порты {best_mut['port_i']} и {best_mut['port_j']}, {best_mut['freq_GHz']:g} ГГц)")
    if best_self is not None:
        print(f"Максимальный |S_ii| по всем портам и частотам: {best_self['max_self_dB']:.2f} дБ "
              f"(порт {best_self['port']}, {best_self['freq_GHz']:g} ГГц)")
    print(f"Время предсказания: {1e3 * dt:.0f} мс на {len(Ms)} частот")
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump({"max_mutual": best_mut, "max_self": best_self, "per_frequency": per_freq,
                       "warnings": sorted(warned)}, f, ensure_ascii=False, indent=2)
        print(f"Результат: {args.output}")


if __name__ == "__main__":
    main()
