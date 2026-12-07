class BCELoss:
    def __call__(self, preds, targets):
        losses = [
            -(y * p.log() + (1 - y) * (1 - p).log()) for p, y in zip(preds, targets)
        ]
        return sum(losses) / len(losses)


class MSELoss:
    def __call__(self, preds, targets):
        losses = [(p - y) ** 2 for p, y in zip(preds, targets)]
        return sum(losses) / len(losses)
