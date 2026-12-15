"""Lossless Markdown/LaTeX reports derived from archived benchmark JSON.

Pure functions over already-written artifacts: no inference, no scoring, no
filesystem writes except the trivial SHA-256 read of the inputs.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from viki.contracts import WORKSPACE_ROOT

EPISODE_FILES = (
    "gt/evaluation.json",
    "intermediates/segmentation/hocap-oracle-v1/evaluation.json",
    "acceptance.json",
    "batch_run.json",
)
STATUS_FILES = ("batch_status.json", "object_batch_status.json")

SNAPSHOT = WORKSPACE_ROOT / "paper/results/hocap/pre_retarget"
OUTPUT = WORKSPACE_ROOT / "paper/thesis/hocap_evaluation_tables.tex"
DESCRIPTORS = {
    "G02": ("whole milk carton", "cooked ham", "chocolate drink powder", "sauce bottle"),
    "G04": ("flapjack mix", "chocolate fudge", "herring fillets can", "crackers box"),
    "G05": ("vegetable oil spread", "body lotion", "peanut chocolate box", "sponge"),
    "G06": ("DVD", "pumpkin creamer", "yellow mustard", "dish brush"),
    "G07": ("game controller", "hot cocoa mix", "dandruff shampoo", "toy axe"),
    "G09": ("candy box", "toy car", "toothpaste box", "chocolate syrup bottle"),
    "G10": ("soup mix", "gel toothpaste", "chocolate biscuit sticks", "body wash"),
    "G11": ("coconut water", "baby powder", "baking soda", "chocolate bar"),
    "G15": ("men's body wash", "dandelion tea", "cooking spray", "joy controller"),
    "G16": ("toilet cleaner", "laundry detergent", "small coconut water", "fabric softener sheets"),
    "G18": ("green tea latte mix", "projector remote", "right shoe", "left shoe"),
    "G19": ("electric screwdriver", "blue spatula", "deodorant", "ping pong paddle"),
    "G20": ("cappuccino mix", "mustard bottle", "toilet cleaner", "dog toy bone"),
    "G21": ("moisturizing lotion", "playing cards", "pink spatula", "blue brush"),
    "G22": ("chocolate bar", "mayomust sauce", "soup mix", "gray spatula"),
}


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _metric(value: float | None, places: int = 2) -> str:
    return "—" if value is None else f"{value:.{places}f}"


def build_results_report(dataset: Path) -> str:
    episodes = sorted(path for path in dataset.iterdir() if path.is_dir())
    hand_status, object_status = (_read(dataset / name) for name in STATUS_FILES)
    for label, status in (("hand", hand_status), ("object", object_status)):
        rows = list(status["sequences"].values())
        if len(rows) != len(episodes):
            raise ValueError(f"{label}: {len(rows)} status rows for {len(episodes)} episodes")
        if any((row.get("eight", row)).get("status") != "complete" for row in rows):
            raise ValueError(f"{label}: batch contains unfinished rows")

    lines = [
        "# HO-Cap PnP: дневник полного прогона (2026-10-13)",
        "",
        f"Источник: `data/datasets/hocap_eightview/`; {len(episodes)} эпизодов. "
        "Статусы обеих очередей: complete для каждого эпизода, без пропусков.",
        "",
        "## Протокол и ограничения",
        "",
        "- 8 RealSense RGB-D ракурсов; MediaPipe CPU, калиброванная триангуляция; "
        "точное сопоставление по номеру кадра в `hocap_tag_1`. "
        "Детали и ревизия датасета — в сырых статусах и "
        "`docs/2026-10-13-hocap-batch-protocol.md`.",
        "- Референс кисти и объектов — опубликованные полуавтоматические аннотации "
        "HO-Cap, не независимый mocap. MPJPE, p95 и PCK считаются только по "
        "сопоставленным суставам; coverage — их доля среди референсных.",
        "- Объектный трекер получает опубликованные instance-маски (oracle), "
        "а не предсказывает сегментацию. Сравниваются относительные позы после "
        "одного правого SE(3)-совмещения локальной системы объекта на первом "
        "уверенном кадре. Это drift, не абсолютная локализация.",
        "- Ошибки по неподвижным периодам могут занижать сложность движения. "
        "Выброс `subject_7-20231023_162803 / G18_2` оставлен как limitation. "
        "Эти результаты не валидируют калибровку локальных Kinect и не "
        "доказывают безопасность или физический успех ретаргета.",
        "",
        "## Кисть по эпизодам (Prepare: smoothed_all)",
        "",
        "| Эпизод | Кадры | Coverage | MPJPE, мм | p95, мм | PCK@20 | PCK@50 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    object_rows = []
    matched_total = gt_total = 0
    weighted_error = 0.0
    for episode in episodes:
        hand = _read(episode / EPISODE_FILES[0])
        score = hand["prepare"]["smoothed_all"]
        gt_total += score["gt_joints"]
        matched_total += score["matched_joints"]
        weighted_error += score["mpjpe_mm"] * score["matched_joints"]
        lines.append(
            f"| `{episode.name.split('_105322')[0]}` | {hand['frame_count']} | "
            f"{_metric(score['coverage'], 4)} | {_metric(score['mpjpe_mm'])} | "
            f"{_metric(score['p95_mm'])} | {_metric(score['pck_20mm'], 4)} | "
            f"{_metric(score['pck_50mm'], 4)} |"
        )
        objects = _read(episode / EPISODE_FILES[1])["objects"]
        for object_id, metrics in sorted(objects.items()):
            object_rows.append((episode.name.split('_105322')[0], object_id, metrics))
    lines.extend([
        "",
        f"Суммарно: {matched_total}/{gt_total} сопоставленных суставов "
        f"(coverage {_metric(matched_total / gt_total, 4)}); "
        f"взвешенный по сопоставленным суставам MPJPE "
        f"{_metric(weighted_error / matched_total)} мм. "
        "Сводный p95 из отдельных p95 не вычислялся: без распределения "
        "покадровых ошибок он был бы некорректен.",
        "",
        "## Объекты по эпизодам",
        "",
        "| Эпизод | Объект | Coverage | Смещение mean/p95, мм | Поворот mean/p95, ° | Якорь, кадр |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for name, object_id, score in object_rows:
        lines.append(
            f"| `{name}` | `{object_id}` | {_metric(score['coverage'], 4)} | "
            f"{_metric(score['translation_mean_mm'])} / {_metric(score['translation_p95_mm'])} | "
            f"{_metric(score['rotation_mean_deg'])} / {_metric(score['rotation_p95_deg'])} | "
            f"{score['anchor_frame']} |"
        )
    lines.extend([
        "",
        f"Объектных треков: {len(object_rows)}. Числа в таблицах округлены "
        "только для чтения; далее приведены исходные файлы без изменения "
        "содержимого, с SHA-256 каждого файла.",
        "",
        "## Полные исходные JSON",
        "",
    ])
    for path in [*(dataset / name for name in STATUS_FILES),
                 *(episode / name for episode in episodes for name in EPISODE_FILES)]:
        raw = path.read_bytes()
        json.loads(raw)
        lines.extend([
            f"### `{path.relative_to(dataset)}`",
            "",
            f"SHA-256: `{hashlib.sha256(raw).hexdigest()}`",
            "",
            "```json",
            raw.decode("utf-8").rstrip("\n"),
            "```",
            "",
        ])
    return "\n".join(lines)


def build_retarget_report(status_path: Path) -> str:
    raw = status_path.read_bytes()
    status = json.loads(raw)
    episodes = status["episodes"]
    rows = sorted(episodes.items())
    complete = sum(row["status"] == "complete" for _, row in rows)
    lines = [
        "# HO-Cap retarget: численный дневник (2026-10-14)",
        "",
        f"Эпизодов: {len(rows)}, завершено: {complete}, "
        f"не завершено: {len(rows) - complete}. "
        f"Источник: `{status_path.as_posix()}`.",
        "",
        "UR10 + Robotiq 2F-85; hand-only IK, без cube-object grasp. "
        "База `[0, -1.0, 0]` и бесконечная плоскость стола `z=0` "
        "заданы в `hocap_tag_1`. Искусственный подход из robot-home "
        "отключён (`approach_sec=0`): оценивается только записанная "
        "демонстрация, безопасный переход из home этим тестом не доказан. "
        "Для этого HO-Cap батча IK инициализирован нулевым суставным вектором; "
        "для левой и правой руки используются разные фиксированные palm-to-TCP "
        "повороты. Значение `complete` означает, что численный план построен, "
        "а не что демонстрация исполнена роботом или прошла физическую проверку. "
        "Жёсткая столешница ограничивает "
        "движущиеся collision bodies и contact points захвата, но её реальная "
        "высота не измерена независимо. Стол не является конечной mesh-геометрией; "
        "человек и предметы не участвуют в collision avoidance. Это не "
        "гарантия физической безопасности или успешного захвата.",
        "",
        "Сначала 676-кадровый smoke. Батч допускается при RMSE позиции "
        "≤30 мм, p95 ≤50 мм, RMSE ориентации ≤45°, минимальном зазоре "
        "плоскости ≥−0.1 мм, self-collision margin ≥−0.1 мм и конечных "
        "суставах. Это операционный gate, не научный порог качества.",
        "",
        "| Эпизод | Статус | Кадры | RMSE позиции, мм | p95, мм | RMSE ориентации, ° | Поправка скорости, мрад | Мин. зазор до плоскости, мм | Мин. self-collision margin, мм |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for episode, row in rows:
        score = row.get("metrics", {})

        def fmt(key: str) -> str:
            value = score.get(key)
            return "—" if value is None else f"{value:.2f}"

        collision = score.get("min_collision_margin")
        collision_mm = "—" if collision is None else f"{collision * 1000:.2f}"
        repair = score.get("velocity_repair_max_rad")
        repair_mrad = "—" if repair is None else f"{repair * 1000:.3f}"
        lines.append(
            f"| `{episode.split('_105322')[0]}` | {row['status']} | "
            f"{row.get('frames', '—')} | {fmt('position_rmse_mm')} | "
            f"{fmt('position_p95_mm')} | {fmt('orientation_rmse_deg')} | "
            f"{repair_mrad} | {fmt('min_floor_margin_mm')} | {collision_mm} |"
        )
    lines.extend([
        "",
        "Ниже исходный JSON статуса целиком, без округления и без удаления "
        "полей. Полный `plan.h5` каждого успешного эпизода остаётся рядом "
        "с входным `cln.npz`; его `metrics_json` и `config_json` скопированы "
        "в статус без изменения значений.",
        "",
        f"SHA-256 статуса: `{hashlib.sha256(raw).hexdigest()}`",
        "",
        "```json",
        raw.decode("utf-8").rstrip("\n"),
        "```",
        "",
    ])
    return "\n".join(lines)


def _verify_snapshot() -> None:
    paths = set()
    for line in (SNAPSHOT / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        path = SNAPSHOT / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"snapshot hash mismatch: {path}")
        paths.add(name)
    if len(paths) != 114:
        raise ValueError(f"expected 114 archived JSON files, found {len(paths)}")


def _short_name(name: str) -> str:
    parts = name.split("_")
    return f"S{parts[1]}/{parts[3]}"


def build_tables() -> str:
    _verify_snapshot()
    folders = sorted((SNAPSHOT / "episodes").iterdir())
    if len(folders) != 28:
        raise ValueError(f"expected 28 episodes, found {len(folders)}")
    hand_rows = []
    object_rows = []
    for folder in folders:
        hand = _read(folder / "gt/evaluation.json")
        objects = _read(folder / "intermediates/segmentation/hocap-oracle-v1/evaluation.json")
        score = hand["prepare"]["smoothed_all"]
        if hand["episode"] != folder.name or len(objects["objects"]) != 4:
            raise ValueError(f"invalid episode: {folder}")
        hand_rows.append((folder.name, hand["frame_count"], score))
        for object_id, result in sorted(objects["objects"].items()):
            group, number = object_id.split("_")
            if not (group in DESCRIPTORS and 1 <= int(number) <= 4):
                raise ValueError(f"unknown object: {object_id}")
            object_rows.append((folder.name, object_id, result))
    if len(object_rows) != 112:
        raise ValueError("expected 112 object tracks")

    lines = [
        r"\begin{longtable}{lrrrrrr}",
        r"\caption{Eight-view HO-Cap hand results by sequence; PCK values are percentages.}\label{tab:hocap-hand-detail}\\",
        r"\toprule Sequence & Frames & Matched & MPJPE & P95 & PCK@20 & PCK@50 \\",
        r"\midrule\endfirsthead",
        r"\toprule Sequence & Frames & Matched & MPJPE & P95 & PCK@20 & PCK@50 \\",
        r"\midrule\endhead",
    ]
    for name, frames, score in hand_rows:
        lines.append(
            f"{_short_name(name)} & {frames} & {score['matched_joints']} & "
            f"{score['mpjpe_mm']:.2f} & {score['p95_mm']:.2f} & "
            f"{score['pck_20mm'] * 100:.2f} & {score['pck_50mm'] * 100:.2f} " + r"\\"
        )
    lines += [r"\bottomrule", r"\end{longtable}", ""]
    lines += [
        r"\begin{longtable}{llrrrrr}",
        r"\caption{Per-object relative-pose tracking after one first-frame SE(3) alignment. T and R are translation in mm and geodesic rotation in degrees.}\label{tab:hocap-object-detail}\\",
        r"\toprule Sequence & Object & Cov. (\%) & T mean & T P95 & R mean & R P95 \\",
        r"\midrule\endfirsthead",
        r"\toprule Sequence & Object & Cov. (\%) & T mean & T P95 & R mean & R P95 \\",
        r"\midrule\endhead",
    ]
    for name, object_id, result in object_rows:
        escaped_object_id = object_id.replace('_', r'\_')
        lines.append(
            f"{_short_name(name)} & {escaped_object_id} & "
            f"{result['coverage'] * 100:.2f} & "
            f"{result['translation_mean_mm']:.2f} & {result['translation_p95_mm']:.2f} & "
            f"{result['rotation_mean_deg']:.2f} & {result['rotation_p95_deg']:.2f} " + r"\\"
        )
    lines += [r"\bottomrule", r"\end{longtable}", ""]
    lines += [
        r"\begin{longtable}{lp{100mm}}",
        r"\caption{Official HO-Cap object identities for the evaluated groups; suffix order is \texttt{\_1} through \texttt{\_4}.}\label{tab:hocap-object-catalog}\\",
        r"\toprule Group & Official object descriptions in suffix order \\",
        r"\midrule\endfirsthead",
        r"\toprule Group & Official object descriptions in suffix order \\",
        r"\midrule\endhead",
    ]
    for group, labels in DESCRIPTORS.items():
        lines.append(f"{group} & {'; '.join(labels)} " + r"\\")
    lines += [r"\bottomrule", r"\end{longtable}", ""]
    return "\n".join(lines)


__all__ = [
    "DESCRIPTORS",
    "EPISODE_FILES",
    "OUTPUT",
    "SNAPSHOT",
    "STATUS_FILES",
    "build_results_report",
    "build_retarget_report",
    "build_tables",
]
