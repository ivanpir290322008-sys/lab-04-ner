import argparse
import json
import random
from collections import Counter
from pathlib import Path

from core import RULES, TYPES, counts, generate, mask, rules, scores

parser = argparse.ArgumentParser()
parser.add_argument('--rules-only', action='store_true')
args = parser.parse_args()
rows = [r for r in generate() if r['split'] == 'test']
reports = Path('reports')
reports.mkdir(exist_ok=True)
predictions = {'Правила': [dict(id=r['id'], entities=rules(r['text'])) for r in rows]}
logs = {}
if not args.rules_only:
    for model in ('scibert', 'rubert'):
        logs[model] = json.loads(Path(f'runs/{model}.json').read_text(encoding='utf-8'))
        predictions[model] = logs[model]['predictions']

out = []
summary = ['| Метод | P микро | R микро | F1 микро | 95% ДИ F1 микро | P макро | R макро | F1 макро | Точность токенов |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
gallery = ['# Галерея ошибок', '', 'Все примеры синтетические. Диапазоны полуоткрытые.']
seen = set()
for method, results in predictions.items():
    assert [r['id'] for r in rows] == [r['id'] for r in results]
    by_row = [counts(row, result['entities']) for row, result in zip(rows, results)]
    per = {t: scores(*(sum(c[t][i] for c in by_row) for i in range(3))) for t in TYPES}
    micro = scores(*(sum(v[k] for v in per.values()) for k in ('tp', 'fp', 'fn')))
    covered = [per[t] for t in (RULES if method == 'Правила' else TYPES)]
    macro = {k: sum(x[k] for x in per.values()) / len(per) for k in ('p', 'r', 'f1')}
    rng = random.Random(42)
    totals = [tuple(sum(c[t][i] for t in TYPES) for i in range(3)) for c in by_row]
    samples = []
    for _ in range(2000):
        sample = rng.choices(totals, k=len(rows))
        samples.append(scores(*(sum(column) for column in zip(*sample)))['f1'])
    samples.sort()
    token_total = sum(r.get('token_total', 0) for r in results)
    accuracy = f"{sum(r['token_correct'] for r in results)/token_total:.3f}" if token_total else '—'
    summary.append(f"| {method} | {micro['p']:.3f} | {micro['r']:.3f} | {micro['f1']:.3f} | "
                   f"[{samples[49]:.3f}; {samples[1949]:.3f}] | {macro['p']:.3f} | {macro['r']:.3f} | {macro['f1']:.3f} | {accuracy} |")
    out += ['', f'## {method}', '', '| Класс | TP | FP | Пропуски (FN) | P | R | F1 |', '|---|---:|---:|---:|---:|---:|---:|']
    for t, v in per.items():
        out.append(f"| {t} | {v['tp']} | {v['fp']} | {v['fn']} | {v['p']:.3f} | {v['r']:.3f} | {v['f1']:.3f} |")
    if method == 'Правила':
        out += ['', 'Охваченные классы, микро P/R/F1: ' + '/'.join(
            f'{v:.3f}' for k, v in scores(*(sum(x[k] for x in covered) for k in ('tp', 'fp', 'fn'))).items()
            if k in ('p', 'r', 'f1')) + '.']
    confusion = Counter()
    boundary = Counter()
    for row, result in zip(rows, results):
        gold = {tuple(e[:3]) for e in row['entities']}
        pred = set(map(tuple, result['entities']))
        by_span = {e[:2]: e[2] for e in pred}
        unmatched = gold - pred
        false = pred - gold
        for a, b, t in gold:
            confusion[t, by_span.get((a, b), '∅')] += 1
        for a, b, t in pred:
            if not any(g[:2] == (a, b) for g in gold):
                confusion['∅', t] += 1
        pairs = [(g, p) for g in unmatched for p in false if g[2] == p[2]
                 and g[:2] != p[:2] and max(g[0], p[0]) < min(g[1], p[1])]
        for g, p in pairs:
            boundary['узкая' if g[0] <= p[0] and p[1] <= g[1] else
                     'широкая' if p[0] <= g[0] and g[1] <= p[1] else 'сдвиг'] += 1
        if (unmatched or false) and ((method, row['id']) not in seen):
            missing = ', '.join(f'{t} {a}:{b}' for a, b, t in sorted(unmatched)) or '—'
            extra = ', '.join(f'{t} {a}:{b}' for a, b, t in sorted(false)) or '—'
            notes = []
            if result.get('truncated'):
                notes.append('Контекст усечён, хвост учитывается в пропусках.')
            if row['text'].startswith('Синдром Рейно') and false:
                notes.append('Отрицательная запись: синдром и числовые показатели относятся к клиническому контексту.')
            if pairs:
                notes.append('Есть пересечение с сущностью того же типа и расхождение границ.')
            if any(g[:2] == p[:2] for g in unmatched for p in false):
                notes.append('Границы совпали, тип перепутан.')
            if method != 'Правила' and set(rules(row['text'])) != (pred & {e for e in pred if e[2] in RULES}):
                notes.append('Правила и модель расходятся на классах контактов или идентификатора.')
            gallery += ['', f"## {method}, запись {row['id']}", '', f'Пропуски: {missing}. Лишние: {extra}.',
                        ' '.join(notes), '', '```text', row['text'], '```', '', 'После маскирования:', '',
                        '```text', mask(row['text'], pred), '```']
            seen.add((method, row['id']))
    labels = (*TYPES, '∅')
    out += ['', 'Матрица типов по совпадающим границам. Строки — эталон, столбцы — прогноз. ∅ — отсутствующая сущность.',
            '', '| Эталон | ' + ' | '.join(labels) + ' |', '|---|' + '---:|' * len(labels)]
    for t in labels:
        out.append(f'| {t} | ' + ' | '.join(str(confusion[t, u]) for u in labels) + ' |')
    out += ['', 'Пересекающиеся ошибочные пары того же типа: ' +
            ', '.join(f'{key} — {boundary[key]}' for key in ('узкая', 'широкая', 'сдвиг')) + '.']
gauges = ['# Результаты на тестовой выборке', '',
          'Строгое совпадение типа и обеих границ. Макро усредняется по восьми классам.',
          'Процентильный бутстрэп на уровне записей: 2000 повторов, seed 42.',
          'Интервал условен на данном тестовом шаблоне.', '']
(reports / ('rules.md' if args.rules_only else 'lab04-results.md')).write_text(
    '\n'.join(gauges + summary + out) + '\n', encoding='utf-8')
if not args.rules_only:
    for name, log in logs.items():
        (reports / f'{name}-run.json').write_text(json.dumps(
            {k: v for k, v in log.items() if k != 'predictions'}, ensure_ascii=False, indent=2), encoding='utf-8')
    (reports / 'lab04-errors.md').write_text('\n'.join(gallery) + '\n', encoding='utf-8')

