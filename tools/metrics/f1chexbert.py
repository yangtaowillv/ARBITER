import torch
import os
import logging
import numpy as np
import torch.nn as nn
import pandas as pd
import warnings

from collections import OrderedDict
from transformers import BertTokenizer
from transformers import BertModel, AutoModel, AutoConfig
from sklearn.metrics import classification_report, accuracy_score
from sklearn.metrics._classification import _check_targets
from sklearn.utils.sparsefuncs import count_nonzero

warnings.filterwarnings("ignore")
logging.getLogger("urllib3").setLevel(logging.ERROR)


def generate_attention_masks(batch, source_lengths, device):
    masks = torch.ones(batch.size(0), batch.size(1), dtype=torch.float)
    for idx, src_len in enumerate(source_lengths):
        masks[idx, src_len:] = 0
    return masks.to(device)


class bert_labeler(nn.Module):
    def __init__(self, p=0.1, freeze_embeddings=False, model_checkpoint=None, **kwargs):
        super(bert_labeler, self).__init__()

        config = AutoConfig.from_pretrained(model_checkpoint)
        self.bert = AutoModel.from_config(config)
        if freeze_embeddings:
            for param in self.bert.embeddings.parameters():
                param.requires_grad = False

        self.dropout = nn.Dropout(p)
        hidden_size = self.bert.pooler.dense.in_features
        self.linear_heads = nn.ModuleList([nn.Linear(hidden_size, 4, bias=True) for _ in range(13)])
        self.linear_heads.append(nn.Linear(hidden_size, 2, bias=True))

    def forward(self, source_padded, attention_mask):
        device = next(self.bert.parameters()).device
        source_padded = source_padded.to(device)
        attention_mask = attention_mask.to(device)
        final_hidden = self.bert(source_padded, attention_mask=attention_mask)[0]
        cls_hidden = final_hidden[:, 0, :].squeeze(dim=1)
        cls_hidden = self.dropout(cls_hidden)
        out = []
        for i in range(14):
            out.append(self.linear_heads[i](cls_hidden))
        return out


def tokenize(impressions, tokenizer):
    imp = impressions.str.strip()
    imp = imp.replace('\n', ' ', regex=True)
    imp = imp.replace(r'\s+', ' ', regex=True)
    impressions = imp.str.strip()
    new_impressions = []
    for i in (range(impressions.shape[0])):
        tokenized_imp = tokenizer.tokenize(impressions.iloc[i])
        if tokenized_imp:
            res = tokenizer.encode_plus(tokenized_imp)['input_ids']
            if len(res) > 512:
                res = res[:511] + [tokenizer.sep_token_id]
            new_impressions.append(res)
        else:
            new_impressions.append([tokenizer.cls_token_id, tokenizer.sep_token_id])
    return new_impressions


class F1CheXbert(nn.Module):
    def __init__(self, refs_filename=None, hyps_filename=None, device=None, model_checkpoint=None,
                 chexbert_checkpoint=None, tokenizer_checkpoint=None, batch_size=16, **kwargs):
        super(F1CheXbert, self).__init__()
        if not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError('batch_size must be a positive integer')
        self.batch_size = batch_size
        self.refs_filename = refs_filename
        self.hyps_filename = hyps_filename

        if device is None:
            device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        self.device = torch.device(device)

        self.tokenizer = BertTokenizer.from_pretrained(tokenizer_checkpoint)
        self.model = bert_labeler(model_checkpoint=model_checkpoint)

        state_dict = torch.load(chexbert_checkpoint, map_location=self.device)['model_state_dict']
        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            name = k.replace('module.', '')
            new_state_dict[name] = v

        self.model.load_state_dict(new_state_dict, strict=False)
        self.model = self.model.to(self.device)
        self.model = self.model.eval()

        for name, param in self.model.named_parameters():
            param.requires_grad = False

        self.target_names = [
            "Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Opacity", "Lung Lesion", "Edema",
            "Consolidation", "Pneumonia", "Atelectasis", "Pneumothorax", "Pleural Effusion", "Pleural Other",
            "Fracture", "Support Devices", "No Finding"]

        self.target_names_5 = ["Cardiomegaly", "Edema", "Consolidation", "Atelectasis", "Pleural Effusion"]
        self.target_names_5_index = np.where(np.isin(self.target_names, self.target_names_5))[0]

    def get_label(self, report, mode="rrg"):
        return self.get_labels([report], mode=mode)[0]

    @torch.inference_mode()
    def get_labels(self, reports, mode="rrg"):
        labels = []
        for start in range(0, len(reports), self.batch_size):
            tokens = tokenize(pd.Series(reports[start:start + self.batch_size]), self.tokenizer)
            lengths = [len(row) for row in tokens]
            batch = torch.full(
                (len(tokens), max(lengths)), self.tokenizer.pad_token_id,
                dtype=torch.long, device=self.device,
            )
            for index, row in enumerate(tokens):
                batch[index, :len(row)] = torch.tensor(row, dtype=torch.long, device=self.device)
            mask = generate_attention_masks(batch, lengths, self.device)
            outputs = self.model(batch, mask)
            classes = torch.stack([head.argmax(dim=1) for head in outputs], dim=1).cpu().tolist()
            labels.extend(self._convert_labels(row, mode) for row in classes)
        return labels

    @staticmethod
    def _convert_labels(out, mode):
        v = []
        if mode == "rrg":
            for c in out:
                if c == 0:
                    v.append('')
                if c == 3:
                    v.append(1)
                if c == 2:
                    v.append(0)
                if c == 1:
                    v.append(1)
            v = [1 if (isinstance(l, int) and l > 0) else 0 for l in v]

        elif mode == "classification":
            for c in out:
                if c == 0:
                    v.append('')
                if c == 3:
                    v.append(-1)
                if c == 2:
                    v.append(0)
                if c == 1:
                    v.append(1)
        else:
            raise NotImplementedError(mode)

        return v

    def forward(self, hyps, refs):
        if self.refs_filename is None:
            refs_chexbert = self.get_labels([report.strip() for report in refs])
        else:
            if os.path.exists(self.refs_filename):
                refs_chexbert = [eval(l.strip()) for l in open(self.refs_filename).readlines()]
            else:
                refs_chexbert = self.get_labels([report.strip() for report in refs])
                open(self.refs_filename, 'w').write('\n'.join(map(str, refs_chexbert)))

        hyps_chexbert = self.get_labels([report.strip() for report in hyps])
        if self.hyps_filename is not None:
            open(self.hyps_filename, 'w').write('\n'.join(map(str, hyps_chexbert)))

        refs_chexbert_5 = [np.array(r)[self.target_names_5_index] for r in refs_chexbert]
        hyps_chexbert_5 = [np.array(h)[self.target_names_5_index] for h in hyps_chexbert]

        accuracy = accuracy_score(y_true=refs_chexbert_5, y_pred=hyps_chexbert_5)
        y_type, y_true, y_pred,_ = _check_targets(refs_chexbert_5, hyps_chexbert_5)
        differing_labels = count_nonzero(y_true - y_pred, axis=1)
        pe_accuracy = (differing_labels == 0).astype(np.float32)

        cr = classification_report(refs_chexbert, hyps_chexbert, target_names=self.target_names, output_dict=True)
        cr_5 = classification_report(refs_chexbert_5, hyps_chexbert_5, target_names=self.target_names_5,
                                     output_dict=True)

        return accuracy, pe_accuracy, cr, cr_5

    def train(self, mode: bool = True):
        mode = False
        self.training = mode
        for module in self.children():
            module.train(mode)
        return self
