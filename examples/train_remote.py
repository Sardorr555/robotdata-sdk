"""Train a small PyTorch model on versions from a Team server and report every step.

    export ROBOTDATA_KEY=<trainer key>
    python examples/train_remote.py https://team.example.com <dataset id>
"""

import sys
from pathlib import Path

import torch

from robotdata_sdk import Dataset

EPOCHS = 5


def flat(obs: dict[str, torch.Tensor]) -> torch.Tensor:
    return torch.cat([obs[k].float().flatten(1) for k in sorted(obs)], dim=1)


def main(server: str, dataset_id: str, name: str = "mlp-demo") -> None:
    ds = Dataset.connect(server, dataset_id, cache="./robotdata-cache")
    with ds.training_run(name, mode="follow_latest", resume="auto") as run:
        print("run:", run.url)
        model = opt = None
        restored = None
        if run.resumed:  # steps made after the last saved weights will be done again
            point = run.resume_from_checkpoint()
            if point:
                restored = torch.load(point["checkpoint"], weights_only=True)
        for epoch in range(run.next_epoch, EPOCHS):
            total = n = 0.0
            for batch in run.begin_epoch(epoch).torch_loader(batch_size=64):
                x, y = flat(batch.observation), batch.action.float().flatten(1)
                if model is None:
                    model = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 64), torch.nn.ReLU(),
                                                torch.nn.Linear(64, y.shape[1]))
                    opt = torch.optim.Adam(model.parameters(), 1e-3)
                    if restored:
                        model.load_state_dict(restored["model"])
                        opt.load_state_dict(restored["opt"])
                w = batch.mask.float()
                if not w.any():
                    continue  # nothing to learn from here: no step, no report
                loss = (((model(x) - y) ** 2).mean(1) * w).sum() / w.sum()
                opt.zero_grad()
                loss.backward()
                opt.step()
                run.report(batch.ids, {"metrics": {"loss": loss}})
                total, n = total + loss.item(), n + 1
            path = Path(f"{name}-{epoch}.pt")
            torch.save({"model": model.state_dict(), "opt": opt.state_dict()}, path)
            run.end_epoch(epoch, metrics={"loss": total / max(n, 1)}, checkpoint=path.resolve())
            print(f"epoch {epoch}: loss {total / max(n, 1):.4f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
