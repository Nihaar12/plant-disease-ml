import json
from pathlib import Path
import torch
import torch.nn as nn


def load_temperature(path: Path = Path("outputs/calibration/temperature.json")) -> float:
    if not path.exists():
        return 1.0
    data = json.loads(path.read_text(encoding="utf-8"))
    t = float(data.get("temperature", 1.0))
    return t if t > 0 else 1.0


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor, out_path: Path) -> float:
    temp = nn.Parameter(torch.ones(1, device=logits.device) * 1.5)
    optimizer = torch.optim.LBFGS([temp], lr=0.05, max_iter=50)
    nll = nn.CrossEntropyLoss()

    def closure():
        optimizer.zero_grad()
        loss = nll(logits / temp.clamp(min=1e-3), labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    value = float(temp.detach().clamp(min=0.1, max=10.0).item())
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"temperature": round(value, 4)}, indent=2), encoding="utf-8")
    return value