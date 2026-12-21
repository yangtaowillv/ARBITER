import os
import json

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

from tools.cxas_regions import CXAS_REGION_NAMES

IGNORE = -100


def _anatomy_target_path(cache_dir, image_path):
    relative = os.path.normpath(str(image_path)).lstrip(os.sep)
    return os.path.join(cache_dir, os.path.splitext(relative)[0] + '.npz')


def _load_anatomy_target(cache_dir, image_path, num_regions, target_size):
    empty = torch.zeros(num_regions, target_size, target_size, dtype=torch.float32)
    try:
        with np.load(_anatomy_target_path(cache_dir, image_path), allow_pickle=False) as payload:
            target = torch.from_numpy(payload['region_targets'].astype(np.float32))
    except FileNotFoundError:
        return empty, False
    if target.shape[0] != num_regions:
        raise ValueError(f'{image_path}: expected {num_regions} regions, got {tuple(target.shape)}')
    if target.shape[-2:] != (target_size, target_size):
        target = F.interpolate(target.unsqueeze(0), size=(target_size, target_size),
                               mode='bilinear', align_corners=False).squeeze(0)
    return target, True


def _state_labels(value, count):
    if not isinstance(value, (list, tuple)):
        return [IGNORE] * count
    labels = []
    for raw in value[:count]:
        try:
            labels.append(int(raw))
        except (TypeError, ValueError):
            labels.append(IGNORE)
    return labels + [IGNORE] * (count - len(labels))


def _transition_labels(current, prior):
    labels = []
    for cur, pri in zip(current, prior):
        if cur < 0 or pri < 0:
            labels.append(IGNORE)
        elif cur == pri:
            labels.append(0)
        elif pri == 1 and cur in (0, 2):
            labels.append(-1)
        elif pri in (0, 2) and cur == 1:
            labels.append(1)
        else:
            labels.append(IGNORE)
    return labels


def _build_label_index(rows, count):
    index = {}
    for item in rows:
        labels = _state_labels(item.get('labels'), count)
        dicom_id = str(item.get('id', '')).strip()
        if dicom_id:
            index[dicom_id] = labels
        for path in (item.get('anchor_scan') or {}).get('image_path') or []:
            normalized = os.path.normpath(str(path))
            index[normalized] = labels
            index[os.path.splitext(os.path.basename(normalized))[0]] = labels
    return index


def _prior_report_and_labels(prior_study, count, label_index):
    if not prior_study or not isinstance(prior_study, dict):
        return '[NO_PRIOR]', [IGNORE] * count
    latest = prior_study.get('latest_study') or {}
    findings = str(latest.get('findings') or latest.get('impression') or '').strip()
    if not findings:
        return '[NO_PRIOR]', [IGNORE] * count
    labels = latest.get('labels')
    if not isinstance(labels, (list, tuple)):
        image_path = os.path.normpath(str(latest.get('image_path') or ''))
        labels = label_index.get(image_path)
        if labels is None and image_path:
            labels = label_index.get(os.path.splitext(os.path.basename(image_path))[0])
    return '[PRIOR_FINDINGS] ' + findings, _state_labels(labels, count)


class LongitudinalDataset(Dataset):
    def __init__(self, args, split, tokenizer):
        rows = json.loads(open(args['ann_path'], 'r').read())[split]
        count = args['num_findings']
        label_index = _build_label_index(rows, count)
        bos, eos = tokenizer.bos_token, tokenizer.eos_token
        self.examples = []
        for item in rows:
            if len(item['findings_factual_serialization']) == 0:
                continue
            report = item['findings'].strip()
            prior_report, prior_labels = _prior_report_and_labels(item['prior_study'], count, label_index)
            current_labels = _state_labels(item.get('labels'), count)
            self.examples.append({
                'id': f'{item["subject_id"]}_{item["study_id"]}_{item["id"]}',
                'anchor_scan': item['anchor_scan'],
                'align_report': '[FINDINGS] ' + report,
                'reference_report': f'{bos} ' + report + f' {eos}',
                'prior_study': item['prior_study'],
                'prior_report': prior_report,
                'context': {
                    'indication': '[INDICATION] ' + item['indication_pure'],
                    'history': '[HISTORY] ' + item['history_pure'],
                },
                'current_labels': current_labels,
                'prior_labels': prior_labels,
                'transition_labels': _transition_labels(current_labels, prior_labels),
            })
        if args.get('max_samples') is not None:
            self.examples = self.examples[:args['max_samples']]

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]


class LongitudinalCollateFn:
    def __init__(self, args, processor, sep_token):
        self.args = args
        self.processor = processor
        self.sep_token = sep_token

    def _image(self, relative_path):
        image = Image.open(os.path.join(self.args['images_dir'], relative_path))
        return self.processor(image, return_tensors='pt').pixel_values

    def __call__(self, data):
        cache_dir = self.args.get('anatomy_cache_dir')
        num_regions, target_size = len(CXAS_REGION_NAMES), self.args['anatomy_target_size']
        anatomy = None
        if cache_dir:
            empty = (num_regions, target_size, target_size)
            anatomy = {'current': [torch.zeros(empty) for _ in data], 'prior': [torch.zeros(empty) for _ in data],
                       'current_available': [False] * len(data), 'prior_available': [False] * len(data)}

        cur_images, cur_views, pri_images, pri_views, has_pri_idx = [], [], [], [], []
        for i, sample in enumerate(data):
            image_path, view = sample['anchor_scan']['image_path'][0], sample['anchor_scan']['view_position'][0]
            cur_images.append(self._image(image_path))
            cur_views.append(view)
            if anatomy is not None:
                anatomy['current'][i], anatomy['current_available'][i] = _load_anatomy_target(
                    cache_dir, image_path, num_regions, target_size)
            if sample['prior_study'] is not None:
                latest = sample['prior_study']['latest_study']
                has_pri_idx.append(i)
                pri_images.append(self._image(latest['image_path']))
                pri_views.append(latest['view_position'])
                if anatomy is not None:
                    anatomy['prior'][i], anatomy['prior_available'][i] = _load_anatomy_target(
                        cache_dir, latest['image_path'], num_regions, target_size)

        prior_study = None
        if pri_images:
            prior_study = {'image': torch.cat(pri_images, dim=0), 'view_position': pri_views, 'pri_idx': has_pri_idx}
        anatomy_targets = None
        if anatomy is not None:
            anatomy_targets = {
                'current': torch.stack(anatomy['current']),
                'prior': torch.stack(anatomy['prior']),
                'current_available': torch.tensor(anatomy['current_available'], dtype=torch.bool),
                'prior_available': torch.tensor(anatomy['prior_available'], dtype=torch.bool),
            }
        return {
            'image_ids': [s['id'] for s in data],
            'exam_ids': np.array(['_'.join(s['id'].split('_')[:-1]) for s in data]),
            'current_study': {'image': torch.cat(cur_images, dim=0), 'view_position': cur_views},
            'prior_study': prior_study,
            'clinical_context': [s['context']['indication'].strip() + f' {self.sep_token} ' + s['context']['history']
                                 for s in data],
            'prior_report': [s['prior_report'] for s in data],
            'align_report': [s['align_report'] for s in data],
            'reference_report': [s['reference_report'] for s in data],
            'current_labels': torch.tensor([s['current_labels'] for s in data], dtype=torch.long),
            'prior_labels': torch.tensor([s['prior_labels'] for s in data], dtype=torch.long),
            'transition_labels': torch.tensor([s['transition_labels'] for s in data], dtype=torch.long),
            'anatomy_targets': anatomy_targets,
        }
