"""TRAIN-update exponential averages of trainable parameters only.

Python 3.8 / PyTorch 1.9 compatible. This utility never reads data or labels.
Raw weights are used for optimization. Evaluate and checkpoint EMA weights only
inside average_parameters; normal raw parameters are restored afterwards.
Frozen parameters and buffers are never averaged. Context exit also restores
buffers, module modes, requires_grad flags and Python/NumPy/Torch RNG states so
an evaluation or checkpoint operation cannot alter the next training step.
"""
from collections import OrderedDict
from contextlib import contextmanager
import hashlib
import random
import numpy as np
import torch


class ModelEMA:
    """Adaptive EMA with beta_t=min(decay,(1+t)/(10+t)), t starts at one.

    Call update(model) exactly once AFTER each optimizer.step(). The parameter
    set must retain its original names, shapes, devices, dtypes and trainability.
    The shadow copy stays on the same devices and in the same dtype as the
    corresponding model parameters (FP32 in the registered training protocol).
    """
    def __init__(self, model, decay=0.99):
        decay = float(decay)
        if not (0.0 <= decay < 1.0):
            raise ValueError('EMA decay must lie in [0,1)')
        self.decay = decay
        self.update_count = 0
        self._active = False
        named = OrderedDict((n, p) for n, p in model.named_parameters() if p.requires_grad)
        if not named:
            raise ValueError('EMA requires at least one trainable parameter')
        if any(not torch.is_floating_point(p) for p in named.values()):
            raise TypeError('EMA supports floating trainable parameters only')
        self.names = tuple(named)
        self.shadow = OrderedDict((n, p.detach().clone()) for n, p in named.items())
        self.tracked_parameter_count = sum(p.numel() for p in named.values())
        self.last_beta = None

    def _parameters(self, model):
        current = OrderedDict((n, p) for n, p in model.named_parameters() if p.requires_grad)
        if tuple(current) != self.names:
            raise RuntimeError('EMA trainable parameter names or ordering changed')
        for name, p in current.items():
            ref = self.shadow[name]
            if tuple(p.shape) != tuple(ref.shape) or p.dtype != ref.dtype or p.device != ref.device:
                raise RuntimeError('EMA tensor metadata changed: ' + name)
        return current

    @torch.no_grad()
    def update(self, model):
        if self._active:
            raise RuntimeError('Do not update EMA while averaged parameters are installed')
        current = self._parameters(model)
        step = self.update_count + 1
        beta = min(self.decay, (1.0 + step) / (10.0 + step))
        for name, p in current.items():
            self.shadow[name].mul_(beta).add_(p.detach(), alpha=1.0-beta)
        self.update_count = step
        self.last_beta = beta
        return beta

    @torch.no_grad()
    def install_(self, model):
        """Permanently install current averages; does not change modes or flags.

        For ordinary VALID evaluation/saving prefer average_parameters, which
        restores raw weights. This method is intended for an explicit final
        export, not continuation of the original raw optimization trajectory.
        """
        if self._active:
            raise RuntimeError('Do not permanently install EMA inside a swap context')
        for name, p in self._parameters(model).items():
            p.copy_(self.shadow[name])
        return model

    @contextmanager
    def average_parameters(self, model):
        """Temporarily install EMA; restore raw state even if the body raises.

        Does not force eval mode. The caller's evaluation function may use
        model.eval(); exact entry module flags are restored on exit. Buffers
        are copied for restoration only, never included in EMA arithmetic.
        No optimizer step belongs inside this context.
        """
        if self._active:
            raise RuntimeError('Nested EMA swap contexts are not supported')
        params = self._parameters(model)
        backup = OrderedDict((n, p.detach().clone()) for n, p in params.items())
        buffers = [(b, b.detach().clone()) for b in model.buffers()]
        flags = [(p, p.requires_grad) for p in model.parameters()]
        modes = [(module, module.training) for module in model.modules()]
        py_rng = random.getstate()
        np_rng = np.random.get_state()
        cpu_rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        self._active = True
        try:
            with torch.no_grad():
                for name, p in params.items():
                    p.copy_(self.shadow[name])
            yield model
        finally:
            with torch.no_grad():
                for name, p in params.items():
                    p.copy_(backup[name])
                for buffer, value in buffers:
                    buffer.copy_(value)
            for p, flag in flags:
                p.requires_grad_(flag)
            for module, mode in modes:
                module.training = mode
            random.setstate(py_rng)
            np.random.set_state(np_rng)
            torch.set_rng_state(cpu_rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state_all(cuda_rng)
            self._active = False

    def metadata(self):
        return dict(method='TRAIN-update exponential moving average',
                    decay_cap=self.decay,
                    beta_formula='min(decay,(1+t)/(10+t)); t=1 after first optimizer step',
                    update_count=self.update_count,
                    tracked_parameter_count=self.tracked_parameter_count,
                    tracked_tensor_count=len(self.names),
                    shadow_dtypes=sorted(set(str(v.dtype) for v in self.shadow.values())),
                    last_beta=self.last_beta,
                    frozen_parameters_averaged=False,
                    buffers_averaged=False,
                    shadow_origin='initial weights, then TRAIN optimizer updates only',
                    selection_scope='EMA VALID prediction; raw VALID is diagnostic only')

    def shadow_sha256(self):
        """Optional exact shadow fingerprint, normally once at selected export."""
        h = hashlib.sha256()
        for name, tensor in self.shadow.items():
            value = tensor.detach().cpu().contiguous()
            h.update(name.encode('utf-8'))
            h.update(str(value.dtype).encode('ascii'))
            h.update(str(tuple(value.shape)).encode('ascii'))
            h.update(value.numpy().tobytes())
        return h.hexdigest()
