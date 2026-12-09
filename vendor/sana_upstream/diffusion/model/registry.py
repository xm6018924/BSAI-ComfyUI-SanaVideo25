"""Minimal registry (drop-in for mmcv.Registry) so the vendored model runs without mmcv."""


class Registry:
    def __init__(self, name):
        self.name = name
        self._module_dict = {}

    def __contains__(self, key):
        return key in self._module_dict

    def register_module(self, name=None, force=False, module=None):
        def _register(cls):
            self._module_dict[name or cls.__name__] = cls
            return cls

        if module is not None:
            return _register(module)
        return _register

    def get(self, key):
        return self._module_dict.get(key)

    def build(self, cfg, default_args=None):
        if isinstance(cfg, dict):
            cfg = dict(cfg)
            obj_type = cfg.pop("type")
        else:
            obj_type, cfg = cfg, {}
        cls = self._module_dict[obj_type] if isinstance(obj_type, str) else obj_type
        args = dict(default_args or {})
        args.update(cfg)
        return cls(**args)


def build_from_cfg(cfg, registry, default_args=None):
    return registry.build(cfg, default_args)


ATTENTION_BLOCKS = Registry("attention_blocks")
FFN_BLOCKS = Registry("ffn_blocks")
NORM_LAYERS = Registry("norm_layers")
POS_EMBEDS = Registry("pos_embeds")
COMPONENTS = Registry("components")
MODELS = Registry("models")
