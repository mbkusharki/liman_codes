import yaml, os

class Cfg:
    def __init__(self, d: dict): self.__dict__.update(d)

def load_config(path: str) -> Cfg:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    os.makedirs(cfg.get("outputs_dir", "outputs"), exist_ok=True)
    return Cfg(cfg)