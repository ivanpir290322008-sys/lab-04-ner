import argparse
import json
import os
import platform
import random
import time
from pathlib import Path

os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
import numpy as np
import torch
from transformers import AutoModelForTokenClassification, BertTokenizerFast

from core import LABELS, align, decode, generate

parser = argparse.ArgumentParser()
parser.add_argument('model', choices=['scibert', 'rubert'])
parser.add_argument('--weights', type=Path)
args = parser.parse_args()
config = json.loads(Path('configs/models.json').read_text(encoding='utf-8-sig'))
c, h = config[args.model], config['shared']
random.seed(h['seed'])
np.random.seed(h['seed'])
torch.manual_seed(h['seed'])
torch.set_num_threads(min(8, os.cpu_count() or 1))
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
source = str(args.weights) if args.weights else c['id']
source_options = {} if args.weights else {'revision': c['revision']}
tokenizer = BertTokenizerFast.from_pretrained(source, do_lower_case=c['lower'], **source_options)
model = AutoModelForTokenClassification.from_pretrained(
    source, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)),
    label2id={label: i for i, label in enumerate(LABELS)}, **source_options).to(device)
if c['freeze']:
    model.base_model.requires_grad_(False)
optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                              lr=c['lr'], weight_decay=h['weight_decay'])
splits = {s: [row for row in generate() if row['split'] == s] for s in ('train', 'validation', 'test')}


def encode(rows):
    encoded = tokenizer([r['words'] for r in rows], is_split_into_words=True, truncation=True,
                        padding=True, max_length=h['max_length'], return_tensors='pt')
    labels = torch.tensor([align(r['bio'], encoded.word_ids(i)) for i, r in enumerate(rows)])
    return encoded, labels


@torch.inference_mode()
def predict(rows):
    model.eval()
    results = []
    for pos in range(0, len(rows), h['batch']):
        batch = rows[pos:pos+h['batch']]
        encoded, labels = encode(batch)
        outputs = model(**{k: v.to(device) for k, v in encoded.items()}).logits.argmax(-1).cpu()
        for i, row in enumerate(batch):
            positions = [j for j, label in enumerate(labels[i]) if label != -100]
            words = [encoded.word_ids(i)[j] for j in positions]
            preds = [LABELS[outputs[i, j]] for j in positions]
            results.append(dict(id=row['id'], entities=decode(preds, [row['offsets'][w] for w in words]),
                                token_correct=sum(p == row['bio'][w] for p, w in zip(preds, words)),
                                token_total=len(words), truncated=len(words) < len(row['words'])))
    return results


def strict_f1(rows, predictions):
    tp = pred = gold = 0
    for row, result in zip(rows, predictions):
        g = {tuple(e[:3]) for e in row['entities']}
        p = set(result['entities'])
        tp += len(g & p)
        gold += len(g)
        pred += len(p)
    return 2 * tp / (gold + pred)


started = time.monotonic()
best_score, best_state, best_epoch = -1, None, None
history = []
for epoch in range(1, c['epochs'] + 1):
    model.train()
    if c['freeze']:
        model.base_model.eval()
    random.shuffle(splits['train'])
    losses = []
    for pos in range(0, len(splits['train']), h['batch']):
        encoded, labels = encode(splits['train'][pos:pos+h['batch']])
        optimizer.zero_grad()
        result = model(**{k: v.to(device) for k, v in encoded.items()}, labels=labels.to(device))
        result.loss.backward()
        optimizer.step()
        losses.append(result.loss.item())
    score = strict_f1(splits['validation'], predict(splits['validation']))
    history.append(dict(epoch=epoch, loss=sum(losses)/len(losses), validation_f1=score,
                        elapsed=round(time.monotonic()-started, 2)))
    print(history[-1], flush=True)
    if score > best_score:
        best_score, best_epoch = score, epoch
        params = {n for n, p in model.named_parameters() if p.requires_grad}
        best_state = {n: v.detach().cpu().clone() for n, v in model.state_dict().items() if n in params}
model.load_state_dict(best_state, strict=False)
test = predict(splits['test'])
path = Path('runs')
path.mkdir(exist_ok=True)
(path / f'{args.model}.json').write_text(json.dumps(dict(history=history, best_epoch=best_epoch,
    seconds=round(time.monotonic()-started, 2), python=platform.python_version(), os=platform.platform(),
    torch=torch.__version__, numpy=np.__version__, device=str(device), threads=torch.get_num_threads(),
    cpu=platform.processor(), predictions=test), ensure_ascii=False, indent=2), encoding='utf-8')

