#!/usr/bin/env python3
"""
Обучение мультипольного суррогата (train_surrogate.py) на всех частотах из файлов S-параметров.

Для каждой частоты (freq_idx) обучается своя модель; полюсы из YAML/VTK общие и считаются один раз.
Если в train_surrogate.py THETA_SIGN = 0, знак угла выбирается на первой частоте и дальше фиксируется.
Результаты в OUT_DIR:
  model_f<freq_idx>.npz -- веса модели для частоты (читаются train_surrogate.load_model и predict_max_s.py);
  models_index.csv      -- частоты, файлы, вид модели, ошибки на тесте, время обучения;
  poles_f<freq_idx>.csv -- полюсы (и файлы подсеток VTK, если задан YAML).

Запуск:
    python3 train_all_freqs.py [antennas.yaml] g1.csv s1.csv g2.csv s2.csv ...
    python3 train_all_freqs.py                 # файлы и YAML из настроек train_surrogate.py
Остальные настройки (порог, порядки, модель через Z, экран, ...) -- в train_surrogate.py.
"""
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_surrogate as T  # noqa: E402

# ============================== Настройки ==============================
OUT_DIR = "surrogate_models"
FREQ_INDICES = None          # None -- все freq_idx из файлов; или список, например [0, 3, 5]
DIAGNOSTICS = False          # графики и диагностика промахов для каждой частоты (дольше)
# ======================================================================


def parse_args():
    files, yaml_path = T.POOLS, T.ANTENNAS_YAML
    args = sys.argv[1:]
    if args and args[0].lower().endswith((".yaml", ".yml")):
        yaml_path, args = args[0], args[1:]
    if args:
        if len(args) % 2:
            raise SystemExit("нужны пары файлов: геометрия S-параметры ...")
        files = list(zip(args[0::2], args[1::2]))
    return files, yaml_path


def frequencies(files):
    """Все freq_idx из файлов S-параметров -> DataFrame (freq_idx, freq_GHz), по возрастанию freq_idx."""
    found = {}
    for _, sfile in files:
        s = pd.read_csv(sfile)
        s.columns = [str(c).strip() for c in s.columns]
        for fi, g in s.groupby("freq_idx")["freq_GHz"]:
            found.setdefault(int(fi), []).append((sfile, float(g.min()), float(g.max())))
    rows = []
    for fi in sorted(found):
        vals = found[fi]
        lo, hi = min(v[1] for v in vals), max(v[2] for v in vals)
        if hi - lo > 1e-9 * max(abs(hi), 1.0):
            raise SystemExit(f"freq_idx = {fi}: разные частоты в файлах ({lo} ... {hi} ГГц)")
        if len(vals) < len(files):
            print(f"  ВНИМАНИЕ: freq_idx = {fi} есть не во всех файлах S-параметров -- частота пропущена")
            continue
        rows.append({"freq_idx": fi, "freq_GHz": lo})
    return pd.DataFrame(rows)


def main():
    files, yaml_path = parse_args()
    if not T.SHARED_ACROSS_POOLS:
        raise SystemExit("нужна одна модель на все пулы: SHARED_ACROSS_POOLS = True в train_surrogate.py")
    os.makedirs(OUT_DIR, exist_ok=True)
    T.OUT_DIR = OUT_DIR
    t0 = time.time()
    freqs = frequencies(files)
    if FREQ_INDICES is not None:
        freqs = freqs[freqs["freq_idx"].isin(FREQ_INDICES)]
    if freqs.empty:
        raise SystemExit("нет частот для обучения")
    print(f"Частоты ({len(freqs)}): " + ", ".join(f"{r.freq_idx}: {r.freq_GHz:g} ГГц" for r in freqs.itertuples()))

    rng = np.random.default_rng(T.SEED)
    models = model_of = None
    labels0 = None
    t_poles = 0.0
    summary = []
    for r in freqs.itertuples():
        fi = int(r.freq_idx)
        T.FREQ_IDX = fi
        print(f"\n{'#' * 70}\n#  freq_idx = {fi}: {r.freq_GHz:g} ГГц\n{'#' * 70}")
        obs, n_ant, freq = T.load_pools(files, fi)
        geometry, labels, diag = obs.attrs["geometry"], obs.attrs["labels"], obs.attrs["diag"]
        obs.attrs = {}
        if models is None:
            t_p = time.time()
            models, model_of = T.antenna_models(n_ant, labels, yaml_path)
            t_poles = time.time() - t_p
            labels0 = list(labels)
        elif list(labels) != labels0:
            raise SystemExit(f"freq_idx = {fi}: другой набор антенн {labels} (было {labels0})")
        t_f = time.time()
        R = T.run(obs, diag, models, model_of, freq, f"f = {freq:g} ГГц", rng, geometry, n_ant)
        t_f = time.time() - t_f
        sgn, k = R["sgn"], R["k"]
        if T.THETA_SIGN == 0:
            T.THETA_SIGN = sgn
            print(f"  знак угла {sgn:+d} выбран на этой частоте и зафиксирован для остальных")
        final_model, final_zeta = (R["zmodel"], R["zeta"]) if R["use_z"] else (R["direct"], None)
        tr = obs["train"].to_numpy()
        y = obs["S_ij_dB"].to_numpy(float)
        xy = obs.loc[tr, ["xi", "yi"]].to_numpy(float)
        path = os.path.join(OUT_DIR, f"model_f{fi}.npz")
        T.save_model(path, final_model, models, model_of, labels, sgn, k, freq, final_zeta,
                     threshold_db=T.THRESHOLD_DB,
                     train_min_dist_mm=float(obs.loc[tr, "dist_mm"].min()),
                     train_box_mm=np.array([xy[:, 0].min(), xy[:, 0].max(), xy[:, 1].min(), xy[:, 1].max()]))
        T.save_poles_csv(os.path.join(OUT_DIR, f"poles_f{fi}.csv"), models, sgn)
        if DIAGNOSTICS:
            T.plots(obs, R["pred"], os.path.join(OUT_DIR, f"fit_f{fi}.png"), T.THRESHOLD_DB)
            T.diagnostics(obs, R["pred"], geometry, k, sgn, os.path.join(OUT_DIR, f"diag_f{fi}"))
        mt = T.metrics(y[~tr], R["pred"][~tr], T.THRESHOLD_DB)
        summary.append({"freq_idx": fi, "freq_GHz": freq, "file": os.path.basename(path),
                        "model_kind": "z" if R["use_z"] else "direct", "order": R["order"], "theta_sign": sgn,
                        "test_within3_pct": 100 * mt["within3"], "test_mae_dB": mt["mae"],
                        "test_pass_pct": 100 * mt["pass"], "train_s": t_f})
        print(f"  сохранено: {path}")

    idx = pd.DataFrame(summary)
    idx.to_csv(os.path.join(OUT_DIR, "models_index.csv"), index=False)
    print(f"\n{'=' * 70}\nИтог по частотам (тест, взаимные S_ij):")
    for s in summary:
        print(f"  {s['freq_GHz']:8g} ГГц (freq_idx {s['freq_idx']}): {s['model_kind']:<6} "
              f"|ошибка| <= 3 дБ {s['test_within3_pct']:5.1f}%, MAE {s['test_mae_dB']:.2f} дБ, "
              f"годных с порогом {s['test_pass_pct']:5.1f}%; обучение {s['train_s']:.0f} с")
    print(f"Полюсы: {t_poles:.1f} с; всего {time.time() - t0:.0f} с")
    print(f"Модели: {OUT_DIR}/model_f*.npz, сводка: {OUT_DIR}/models_index.csv")


if __name__ == "__main__":
    main()
