import torch


class RandomGain:
    def __init__(self, min_db=-6.0, max_db=6.0, p=0.5):
        if min_db > max_db:
            raise ValueError("min_db must not exceed max_db")
        if not 0 <= p <= 1:
            raise ValueError("p must be between 0 and 1")

        self.min_db = min_db
        self.max_db = max_db
        self.p = p

    def __call__(self, item):
        if torch.rand(()).item() >= self.p:
            return item

        db = torch.empty(()).uniform_(self.min_db, self.max_db).item()
        gain = 10 ** (db / 20)

        result = dict(item)
        result["mix"] = item["mix"] * gain
        result["sources"] = item["sources"] * gain
        return result