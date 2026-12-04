class Registry:
    def __init__(self, name: str):
        self._name = name
        self._module_dict = {}

    def register(self, name: str = None):
        def _register(cls):
            key = name if name is not None else cls.__name__
            if key in self._module_dict:
                raise KeyError(f"{key} is already registered in {self._name}")
            self._module_dict[key] = cls
            return cls
        return _register

    def build(self, cfg: dict, **extra_kwargs):
        cfg = cfg.copy()
        obj_type = cfg.pop("type")
        if obj_type not in self._module_dict:
            raise KeyError(
                f"{obj_type} is not registered in {self._name}. "
                f"Available: {list(self._module_dict.keys())}"
            )
        return self._module_dict[obj_type](**cfg, **extra_kwargs)


BACKBONES = Registry("backbones")
HEADS = Registry("heads")
DETECTORS = Registry("detectors")
DATASETS = Registry("datasets")
AUGMENTATIONS = Registry("augmentations")
