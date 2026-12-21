from pathlib import Path
from torchmetrics import Metric
import os
import pandas as pd
import time
import torch


class ReportLogger(Metric):
    is_differentiable = False
    full_state_update = False

    def __init__(
            self,
            exp_dir: str,
            split: str,
            dist_sync_on_step: bool = False,
    ):
        super().__init__(dist_sync_on_step=dist_sync_on_step)
        self.exp_dir = exp_dir
        self.split = split

        self.add_state('reports', default=[])

        self.save_dir = os.path.join(self.exp_dir, 'generated_reports')

        Path(self.save_dir).mkdir(parents=True, exist_ok=True)

    def _apply(self, fn, *args, **kwargs):
        return self

    def update(self, generated_reports, dicom_ids=None, reference_reports=None):
        assert isinstance(generated_reports, list), '"reports" must be a list of strings.'
        assert all(isinstance(i, str) for i in generated_reports), 'Each element of "reports" must be a string.'
        if reference_reports is None:
            for (i, j) in zip(generated_reports, dicom_ids):
                self.reports.append({'dicom_id': j, 'generated_report': i})
        else:
            for (i, j, l) in zip(generated_reports, dicom_ids, reference_reports):
                self.reports.append({'dicom_id': j, "reference_report": l, 'generated_report': i})

    def compute(self, epoch):
        if torch.distributed.is_initialized():
            reports_gathered = [None] * torch.distributed.get_world_size()
            torch.distributed.all_gather_object(reports_gathered, self.reports)
            self.reports = [j for i in reports_gathered for j in i]

        return self.log(epoch)

    def log(self, epoch):
        def save():
            df = pd.DataFrame(self.reports).drop_duplicates(subset='dicom_id')

            df.to_csv(
                os.path.join(self.save_dir, f'{self.split}_epoch-{epoch}_{time.strftime("%d-%m-%Y_%H-%M-%S")}.csv'),
                index=False,
            )

        if not torch.distributed.is_initialized():
            save()
        elif torch.distributed.get_rank() == 0:
            save()
