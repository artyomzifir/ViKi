# RQ3 D9: заморозка протокола и пересчёт acceptance (25.12.2026)

Статусы `bases.json` переведены в `frozen`: размещение, acceptance и
selection_policy. Acceptance зафиксировано как **средняя по кадрам** ошибка:
position_mean <= 30 мм, orientation_mean <= 20°, полное покрытие; геометрическая
допустимость по-прежнему обязательна на всех кадрах. Покадровые пороги 50 мм /
25° остаются диагностикой.

D9 пересчитан без IK по сохранённым `checks.npz`/`metrics.json`:
- всего условий: **468**;
- complete: **467**, timeout: **1** (C7 TL,
  `subject_2-20231022_202617`, iiwa14, B4 — оставлен как timeout);
- accepted по абляциям (все методы/руки, из 72 условий C0–C6 и 36 C7):
  {'C0': 25, 'C1': 20, 'C2': 29, 'C3': 26, 'C4': 24, 'C5': 23, 'C6': 0, 'C7': 16}.

Файлы: `rescored_conditions.csv`, `summary_by_ablation.csv`,
`summary_by_arm_method.csv`, `summary_by_arm.csv`, `summary.json`.
Скрипт: `experiments/numerical-research/rescore_rq3_acceptance.py` (IK не
выполняется).

Итоговый кандидат RQ3.5 зафиксирован в `RQ-3/selection.json`:
B4/C0, `velocity=0.002`, `acceleration=2e-6`, `posture=0`; один пограничный
эпизод UR10 (`170105`, средняя ориентация 20.4° > 20.0°) отмечен явно.
