import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

TYPES = ('ИМЯ', 'ДАТА', 'ТЕЛЕФОН', 'ПОЧТА', 'ИДЕНТИФИКАТОР', 'МЕСТО', 'ОРГАНИЗАЦИЯ', 'ВОЗРАСТ')
LABELS = ['O'] + [f'{p}-{t}' for t in TYPES for p in ('B', 'I')]
SEED = 42
TEMPLATES = {
    'train': ['На осмотре {0}, дата {1}. Контакты: {2}, {3}. Карта {4}. Из {5}, направление от {6}. Возраст: {7}.',
              'Запись от {1}: {0} ({7}).\nМесто: {5}. {6}; контакт {3} или {2}; номер {4}.',
              '{6} передала запись: {4}, {0}, {2}, {3}. Поступление {1}, {5}. Пациенту {7}.'],
    'validation': ['Направлен из {5} в {6}. Данные на {1}: {0}; {7}.\nДля связи {2} и {3}. Полис: {4}.'],
    'test': ['{1}. Из {5} поступила запись на имя {0}. Возраст {7}.\nОтправитель — {6}. Сверить {4}, {3} и {2}.']
}
NEGATIVE = {
    'train': ['Глюкоза {0} ммоль/л. Контроль показателя.', 'При нагрузке пульс {0}. Доза без изменений.'],
    'validation': ['Длительность приступа {0} секунд. Клиническая динамика стабильна.'],
    'test': ['Синдром Рейно. Глюкоза {0} ммоль/л, пульс 87. Контроль через 12 суток.']
}
RULES = {
    'ПОЧТА': r'[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}',
    'ТЕЛЕФОН': r'(?<!\w)(?:\+7|8)[ -]?(?:\(000\)|000)[ -]?\d{3}[ -]?\d{2}[ -]?\d{2}(?!\d)',
    'ИДЕНТИФИКАТОР': r'(?<!\w)УЧ-\d{6}(?!\w)',
}


def tokenize(text):
    return [m.group() for m in re.finditer(r'\w+|[^\w\s]', text)], [
        m.span() for m in re.finditer(r'\w+|[^\w\s]', text)]


def validate(text, entities):
    end = 0
    for start, stop, kind, value in sorted(entities):
        assert end <= start < stop <= len(text)
        assert kind in TYPES and text[start:stop] == value
        end = stop


def bio(text, entities):
    words, offsets = tokenize(text)
    labels = ['O'] * len(words)
    for start, end, kind, _ in entities:
        indices = [i for i, (a, b) in enumerate(offsets) if a >= start and b <= end]
        assert indices and offsets[indices[0]][0] == start and offsets[indices[-1]][1] == end
        for n, i in enumerate(indices):
            labels[i] = ('B-' if n == 0 else 'I-') + kind
    return words, offsets, labels


def generate():
    rng = random.Random(SEED)
    rows = []
    for split, templates in TEMPLATES.items():
        count = {'train': 24, 'validation': 18, 'test': 24}[split]
        for group, template in enumerate(templates):
            for k in range(count):
                id_ = len(rows)
                stem = rng.choice(('Снегозвезд', 'Ветролист', 'Мохоцвет', 'Луногрив'))
                names = [stem + 'ов И. П.', 'А.\nН. ' + stem + 'ову', stem + 'ова-Зорец Л.']
                dates = [f'{k % 28 + 1:02d}.03.2026', f'{k % 28 + 1} марта 2026 г.', f'2026-03-{k % 28 + 1:02d}']
                digits = f'{id_:07d}'
                phones = [f'+7 000 {digits[:3]}-{digits[3:5]}-{digits[5:]}',
                          f'8 (000) {digits[:3]} {digits[3:5]} {digits[5:]}',
                          f'+7-000-{digits[:3]}-{digits[3:5]}-{digits[5:]}']
                values = [names[k % 3], dates[k % 3], phones[k % 3], f'case-{id_}@lab.invalid',
                          f'УЧ-{id_:06d}' if k % 4 else f'УЧ/{id_:06d}',
                          rng.choice(('г. Тихозорск', 'пос. Лунный-Бор', 'с. Снеголесье')),
                          rng.choice(('ГБУЗ «Учебная больница»', 'Клиника «Лунный лист»', 'НИИ «Синтез-Мед»')),
                          f'{rng.randint(35, 92)} лет']
                text, entities = '', []
                for piece in re.split(r'(\{\d\})', template):
                    if re.fullmatch(r'\{\d\}', piece):
                        i = int(piece[1])
                        value = values[i]
                        entities.append((len(text), len(text) + len(value), TYPES[i], value))
                        text += value
                    else:
                        text += piece
                if split == 'test' and k == count - 1:
                    prefix = 'Динамика стабильна. ' * 80
                    text = prefix + text
                    entities = [(a + len(prefix), b + len(prefix), t, s) for a, b, t, s in entities]
                rows.append(record(id_, f'{split}-p{group}', split, text, entities))
        for group, template in enumerate(NEGATIVE[split]):
            for k in range(10):
                rows.append(record(len(rows), f'{split}-n{group}', split, template.format(k + 5), []))
    return rows


def record(id_, group, split, text, entities):
    validate(text, entities)
    words, offsets, labels = bio(text, entities)
    return dict(id=id_, group=group, split=split, text=text, entities=entities,
                words=words, offsets=offsets, bio=labels)


def align(labels, word_ids):
    return [LABELS.index(labels[word]) if word is not None and (i == 0 or word != word_ids[i-1])
            else -100 for i, word in enumerate(word_ids)]


def decode(labels, offsets):
    entities = []
    for label, (start, end) in zip(labels, offsets):
        if label == 'O':
            active = False
            continue
        prefix, kind = label.split('-', 1)
        if prefix == 'I' and entities and active and entities[-1][2] == kind:
            entities[-1] = (entities[-1][0], end, kind)
        else:
            entities.append((start, end, kind))
        active = True
    return entities


def rules(text):
    return sorted((m.start(), m.end(), kind) for kind, pattern in RULES.items()
                  for m in re.finditer(pattern, text))


def mask(text, entities):
    merged = []
    for start, end, kind in sorted(entities):
        if not 0 <= start < end <= len(text):
            raise ValueError((start, end))
        if merged and start < merged[-1][1]:
            a, b, t = merged[-1]
            merged[-1] = (a, max(b, end), kind if t == kind else 'ПДН')
        else:
            merged.append((start, end, kind))
    for start, end, kind in reversed(merged):
        text = text[:start] + f'[{kind}]' + text[end:]
    return text


def counts(row, predictions):
    gold = {tuple(e[:3]) for e in row['entities']}
    pred = set(map(tuple, predictions))
    return {t: tuple(sum(e[2] == t for e in s) for s in (gold & pred, pred - gold, gold - pred))
            for t in TYPES}


def scores(tp, fp, fn):
    return dict(tp=tp, fp=fp, fn=fn, p=tp/(tp+fp) if tp+fp else 0,
                r=tp/(tp+fn) if tp+fn else 0, f1=2*tp/(2*tp+fp+fn) if tp+fp+fn else 0)


if __name__ == '__main__':
    path = Path('data/corpus.jsonl')
    payload = ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in generate()).encode()
    path.write_bytes(payload)
    print(len(generate()), hashlib.sha256(payload).hexdigest())

