from torchmetrics import Metric


class NaturalLanguage(Metric):
    is_differentiable = False
    higher_is_better = True

    def __init__(self, dist_sync_on_step=False):
        super().__init__(dist_sync_on_step=dist_sync_on_step)
        self.add_state('pairs', default=[])

    def _apply(self, fn, *args, **kwargs):
        return self

    def update(self, y_hat, y, ids):
        self.pairs.extend(list(zip(y_hat, y, ids)))
