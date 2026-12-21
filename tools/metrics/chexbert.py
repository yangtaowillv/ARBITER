from tools.metrics.natural_language import NaturalLanguage
from tools.metrics.Radgraph import F1RadGraph
from tools.metrics.f1chexbert import F1CheXbert
import logging
import torch


def metric_device():
    return (torch.device('cuda', torch.cuda.current_device())
            if torch.cuda.is_available() else torch.device('cpu'))


def rank_zero_result(compute):
    distributed = torch.distributed.is_initialized()
    result = [None, None]
    if not distributed or torch.distributed.get_rank() == 0:
        try:
            result[0] = compute()
        except Exception as error:
            result[1] = f'{type(error).__name__}: {error}'
    if distributed:
        torch.distributed.broadcast_object_list(result, src=0)
    if result[1] is not None:
        raise RuntimeError(f'Report metric computation failed: {result[1]}')
    return result[0]


class RadGraphMetrics(NaturalLanguage):
    is_differentiable = False
    full_state_update = False

    def __init__(
            self,
            radgraph_path,
            mbatch_size=16,
    ):
        super().__init__(dist_sync_on_step=False)
        self.radgraph_path = radgraph_path
        self.mbatch_size = mbatch_size

    def mini_batch(self, iterable, mbatch_size=1):
        length = len(iterable)
        for i in range(0, length, mbatch_size):
            yield iterable[i:min(i + mbatch_size, length)]

    @staticmethod
    def _deduplicate(table):
        seen = set()
        deduped = {'hyps': [], 'refs': [], 'ids': []}
        for hyp, ref, sample_id in zip(table['hyps'], table['refs'], table['ids']):
            if sample_id in seen:
                continue
            seen.add(sample_id)
            deduped['hyps'].append(hyp)
            deduped['refs'].append(ref)
            deduped['ids'].append(sample_id)
        return deduped

    def compute(self):
        table = {'hyps': [], 'refs': [], 'ids': []}
        for i in self.mini_batch(self.pairs, self.mbatch_size):
            y_hat, y, ids = zip(*i)
            table['hyps'].extend(y_hat)
            table['refs'].extend(y)
            table['ids'].extend(ids)

        if torch.distributed.is_initialized():
            y_hat_gathered = [None] * torch.distributed.get_world_size()
            y_gathered = [None] * torch.distributed.get_world_size()
            ids_gathered = [None] * torch.distributed.get_world_size()

            torch.distributed.all_gather_object(y_hat_gathered, table['hyps'])
            torch.distributed.all_gather_object(y_gathered, table['refs'])
            torch.distributed.all_gather_object(ids_gathered, table['ids'])

            table['hyps'] = [j for i in y_hat_gathered for j in i]
            table['refs'] = [j for i in y_gathered for j in i]
            table['ids'] = [j for i in ids_gathered for j in i]

        table = self._deduplicate(table)
        model = None
        total = [0.0, 0.0, 0.0]
        count = len(table['hyps'])
        for start in range(0, count, 64):
            end = min(start + 64, count)

            def score_chunk():
                nonlocal model
                if model is None:
                    device = metric_device()
                    model = F1RadGraph(
                        reward_level='all', model_path=self.radgraph_path,
                        cuda=device.index if device.type == 'cuda' else -1,
                    )
                with torch.inference_mode():
                    means, _, _, _ = model(
                        hyps=table['hyps'][start:end], refs=table['refs'][start:end]
                    )
                if end % 256 == 0 or end == count:
                    logging.getLogger(__name__).info('RadGraph scored %d/%d reports', end, count)
                return [float(value) * (end - start) for value in means]

            subtotal = rank_zero_result(score_chunk)
            total = [a + b for a, b in zip(total, subtotal)]

        scores = [value / max(count, 1) for value in total]
        return {
            "F1-Radgraph-simple": scores[0],
            "F1-Radgraph-partial": scores[1],
            "F1-Radgraph-complete": scores[2],
        }


class F1CheXbertMetrics(NaturalLanguage):
    is_differentiable = False
    full_state_update = False

    def __init__(
            self,
            chexbert_path,
            model_path,
            mbatch_size=16,
    ):
        super().__init__(dist_sync_on_step=False)
        self.chexbert_path = chexbert_path
        self.model_path = model_path
        self.mbatch_size = mbatch_size

    def mini_batch(self, iterable, mbatch_size=1):
        length = len(iterable)
        for i in range(0, length, mbatch_size):
            yield iterable[i:min(i + mbatch_size, length)]

    @staticmethod
    def _deduplicate(table):
        seen = set()
        deduped = {'hyps': [], 'refs': [], 'ids': []}
        for hyp, ref, sample_id in zip(table['hyps'], table['refs'], table['ids']):
            if sample_id in seen:
                continue
            seen.add(sample_id)
            deduped['hyps'].append(hyp)
            deduped['refs'].append(ref)
            deduped['ids'].append(sample_id)
        return deduped

    def compute(self):
        table = {'hyps': [], 'refs': [], 'ids': []}
        for i in self.mini_batch(self.pairs, self.mbatch_size):
            y_hat, y, ids = zip(*i)
            table['hyps'].extend(y_hat)
            table['refs'].extend(y)
            table['ids'].extend(ids)

        if torch.distributed.is_initialized():

            y_hat_gathered = [None] * torch.distributed.get_world_size()
            y_gathered = [None] * torch.distributed.get_world_size()
            ids_gathered = [None] * torch.distributed.get_world_size()

            torch.distributed.all_gather_object(y_hat_gathered, table['hyps'])
            torch.distributed.all_gather_object(y_gathered, table['refs'])
            torch.distributed.all_gather_object(ids_gathered, table['ids'])

            table['hyps'] = [j for i in y_hat_gathered for j in i]
            table['refs'] = [j for i in y_gathered for j in i]
            table['ids'] = [j for i in ids_gathered for j in i]

        table = self._deduplicate(table)

        def score_reports():
            f1chexbert = F1CheXbert(chexbert_checkpoint=self.chexbert_path, model_checkpoint=self.model_path,
                                    tokenizer_checkpoint=self.model_path,
                                    device=metric_device(), batch_size=self.mbatch_size)

            accuracy, accuracy_per_sample, chexbert_all, chexbert_5 = f1chexbert(hyps=table['hyps'],
                                                                                 refs=table['refs'])
            chexbert_5_micro_f1 = chexbert_5["micro avg"]
            chexbert_all_micro_f1 = chexbert_all["micro avg"]
            chexbert_5_macro_f1 = chexbert_5["macro avg"]
            chexbert_all_macro_f1 = chexbert_all["macro avg"]

            return {
                "chexbert_5_micro_f1": chexbert_5_micro_f1["f1-score"],
                "chexbert_5_macro_f1": chexbert_5_macro_f1["f1-score"],
                "chexbert_all_micro_p": chexbert_all_micro_f1['precision'],
                "chexbert_all_micro_r": chexbert_all_micro_f1['recall'],
                "chexbert_all_micro_f1": chexbert_all_micro_f1["f1-score"],
                "chexbert_all_macro_p": chexbert_all_macro_f1['precision'],
                "chexbert_all_macro_r": chexbert_all_macro_f1['recall'],
                "chexbert_all_macro_f1": chexbert_all_macro_f1["f1-score"],
                "chexbert_accuracy": accuracy
            }

        return rank_zero_result(score_reports)
