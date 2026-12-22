# -*- coding: utf-8 -*-
"""Nested, prediction-preserving formed-evidence refinement. No new parameters.

The frozen source encoder runs once. Contextualized position vectors are pooled
inside the original two halves; GA/GV and their already-computed alpha stay fixed.
A fine mask intervenes AFTER encoding. It is not raw-input deletion/reencoding.
Compatible with Python 3.8 / PyTorch 1.9.
"""
import math
import numpy as np
import torch
from model import SourceContextTrace, UNIT_IDS

class HierarchicalEvidence:
    def __init__(self, model, split_factor=2):
        if int(split_factor) != split_factor or int(split_factor) not in (1, 2, 4):
            raise ValueError('split_factor must be 1, 2 or 4 children per original half')
        self.model = model
        self.split_factor = int(split_factor)
        self.n = 6*self.split_factor + 2
        self.h = int(model.h)
        self.unit_ids = tuple('%s.%d' % (UNIT_IDS[p], j) for p in range(6)
                              for j in range(self.split_factor)) + ('GA', 'GV')
        self.fine_to_coarse = tuple(p for p in range(6)
                                   for _ in range(self.split_factor)) + (6, 7)
        self.config = dict(rule='nested equal valid-rank partition within each original half',
            split_factor=self.split_factor, raw_segments_per_source=2*self.split_factor,
            generated_units='GA/GV unchanged whole descriptions',
            semantic_status='contextualized feature positions; no semantic or physical-fact label',
            intervention='fixed post-formation vectors and alpha; no reencoding or alpha recomputation',
            K_scope='all fine binary completions; coarse certificates are not inherited',
            model_parameters_added=0)

    def _eval(self):
        if self.model.training:
            raise RuntimeError('Hierarchical diagnosis requires model.eval()')

    @torch.no_grad()
    def form_evidence(self, batch, force_alpha=None):
        self._eval()
        hidden = {}
        calls = {}
        handles = []
        def hook(name):
            def receive(module, inputs, output):
                calls[name] = calls.get(name, 0) + 1
                if not isinstance(output, torch.Tensor):
                    raise TypeError('Source hook output must be a tensor: ' + name)
                hidden[name] = output
            return receive
        targets = [('T', self.model.text_project)]
        for name, prefix in [('A', 'audio'), ('V', 'vision')]:
            targets.append((name, getattr(self.model, prefix+'_context' if self.model.use_av_transformer else prefix+'_project')))
        try:
            for name, module in targets:
                handles.append(module.register_forward_hook(hook(name)))
            coarse = self.model.form_evidence(batch, force_alpha=force_alpha)
        finally:
            for handle in handles:
                handle.remove()
        if tuple(coarse['vectors'].shape[1:]) != (8, 3*self.h):
            raise ValueError('Expected the unchanged SourceContextGSCE eight-unit formation')
        b = len(coarse['vectors']); device = coarse['vectors'].device
        masks = coarse['source_position_masks']
        parent_masks = coarse['segment_position_masks']
        hs = []; weights = []; presences = []; positions = []
        modalities = []
        for mi, name in enumerate(('T', 'A', 'V')):
            valid = masks[mi]
            z = hidden.get(name)
            if z is None:
                if valid.shape[1] != 0:
                    raise RuntimeError('The normal encoder did not produce source ' + name)
                z = coarse['vectors'].new_zeros((b, 0, self.h))
            if z.shape != (b, valid.shape[1], self.h) or calls.get(name, 0) > 1:
                raise ValueError('Unexpected source hook shape/call count: ' + name)
            z = torch.where(valid[..., None], z, torch.zeros_like(z))
            full_count = valid.long().sum(-1)
            this_masks = []
            for half in range(2):
                parent = parent_masks[mi][:, half]
                n = parent.long().sum(-1)
                ranks = parent.long().cumsum(-1)-1
                # floor(rank*k/n) yields nonoverlapping ordered children, including
                # empty children when n<k. The union is exactly the parent mask.
                group = torch.div(ranks*self.split_factor, n.clamp_min(1)[:, None], rounding_mode='floor')
                children = torch.stack([parent & (group == j) for j in range(self.split_factor)], 1)
                count = children.long().sum(-1)
                pooled = torch.where(children[..., None], z[:, None], torch.zeros_like(z[:, None])).sum(2)
                pooled = pooled / count.clamp_min(1).to(z.dtype)[..., None]
                weight = count.to(z.dtype)/full_count.clamp_min(1).to(z.dtype)[:, None]
                hs.extend([pooled[:, j] for j in range(self.split_factor)])
                weights.extend([weight[:, j] for j in range(self.split_factor)])
                presences.extend([count[:, j] > 0 for j in range(self.split_factor)])
                modalities.extend([mi]*self.split_factor)
                this_masks.extend([children[:, j] for j in range(self.split_factor)])
            positions.append(torch.stack(this_masks, 1))
        # Preserve the exact already-formed weighted description vectors: no call
        # to the gate or description encoder is made for the refinement.
        hs.extend([coarse['h'][:, 6], coarse['h'][:, 7]])
        weights.extend([coarse['unit_weight'][:, 6], coarse['unit_weight'][:, 7]])
        presences.extend([coarse['present'][:, 6], coarse['present'][:, 7]])
        modalities.extend([1, 2])
        h = torch.stack(hs, 1); weight = torch.stack(weights, 1)
        present = torch.stack(presences, 1)
        sources = torch.tensor(modalities, dtype=torch.long, device=device)
        slots = torch.eye(3, device=device, dtype=h.dtype)[sources]
        vectors = ((h*weight[..., None])[:, :, None, :]*slots[None, :, :, None]).reshape(b, self.n, 3*self.h)
        return dict(vectors=vectors, vertices=vectors, h=h, weights=weight, unit_weight=weight, present=present,
            unit_modality=sources[None].expand(b, -1), mi=sources[None].expand(b, -1), unit_source=sources[None].expand(b, -1),
            unit_ids=self.unit_ids, fine_to_coarse=self.fine_to_coarse,
            alpha=coarse['alpha'], alpha_raw=coarse['alpha_raw'],
            description=coarse['description'], description_available=coarse['description_available'],
            source_pooled=coarse['source_pooled'], source_position_masks=masks,
            segment_position_masks=tuple(positions), coarse_evidence=coarse,
            formation_hook_calls=calls, hierarchy_config=dict(self.config))

    def lift_coarse_mask(self, keep):
        k = torch.as_tensor(keep)
        if k.ndim not in (1, 2) or k.shape[-1] != 8:
            raise ValueError('A coarse mask must have width eight')
        if not torch.isfinite(k).all() or not ((k == 0) | (k == 1)).all():
            raise ValueError('Coarse mask must be binary and finite')
        ix = torch.tensor(self.fine_to_coarse, device=k.device, dtype=torch.long)
        return k.bool().index_select(-1, ix)

    def coarse_vectors_from_children(self, evidence):
        v = evidence['vectors']
        return torch.stack([v[:, [i for i, p in enumerate(self.fine_to_coarse) if p == j]].sum(1)
                            for j in range(8)], 1)

    def read_evidence(self, evidence, keep=None):
        self._eval()
        vectors = evidence['vectors']; present = evidence['present']
        if tuple(vectors.shape[1:]) != (self.n, 3*self.h):
            raise ValueError('Hierarchy evidence shape differs')
        if keep is None:
            keep = present
        else:
            keep = torch.as_tensor(keep, device=vectors.device)
            if keep.ndim == 1:
                keep = keep[None]
            if keep.ndim != 2 or keep.shape[1] != self.n:
                raise ValueError('Hierarchy gate width differs')
            if not torch.isfinite(keep).all() or not ((keep == 0) | (keep == 1)).all():
                raise ValueError('Hierarchy masks must be binary and finite')
            if len(keep) == 1 and len(vectors) > 1:
                keep = keep.expand(len(vectors), -1)
            if len(vectors) == 1 and len(keep) > 1:
                vectors = vectors.expand(len(keep), -1, -1)
                present = present.expand(len(keep), -1)
            if len(keep) != len(vectors):
                raise ValueError('Hierarchy batch size differs')
        current = present & keep.bool()
        x = (vectors*current[..., None].to(vectors.dtype)).sum(1)
        logit = self.model.blackbox(x).squeeze(-1) + self.model.bias
        return dict(prediction=logit.tanh()*self.model.scale, logit=logit,
                    readout_input=x, pooled=x.reshape(len(x), 3, self.h),
                    evidence=evidence, keep=current)

    def extract_trace(self, evidence, row=0, compact=True, trace_class=None):
        self._eval()
        if any(isinstance(m, torch.nn.Dropout) and m.training for m in self.model.blackbox):
            raise RuntimeError('Trace requires deterministic eval-mode readout')
        if not 0 <= row < len(evidence['vectors']):
            raise IndexError('Row out of range')
        slots = np.flatnonzero(evidence['present'][row].detach().cpu().numpy()) if compact else np.arange(self.n)
        vectors = evidence['vectors'][row, slots].detach().cpu().numpy().astype(np.float64)
        first, act, drop, last = list(self.model.blackbox)
        if not isinstance(act, torch.nn.ReLU) or not isinstance(drop, torch.nn.Dropout):
            raise RuntimeError('Unchanged one-ReLU readout required')
        cls = SourceContextTrace if trace_class is None else trace_class
        t = cls.__new__(cls)
        t.c = vectors @ first.weight.detach().cpu().numpy().astype(np.float64).T
        t.b = first.bias.detach().cpu().numpy().astype(np.float64)
        t.w = last.weight.detach().cpu().numpy().astype(np.float64).ravel()
        t.o = float(last.bias.detach().cpu()) + float(self.model.bias.detach().cpu())
        t.n = len(slots); t.scale = self.model.scale
        t.unit_indices = slots; t.unit_ids = tuple(self.unit_ids[i] for i in slots)
        return t

    def registry(self, evidence, row=0):
        entries = []
        for mi, name in enumerate(('T', 'A', 'V')):
            masks = evidence['segment_position_masks'][mi][row]
            for local in range(2*self.split_factor):
                index = mi*2*self.split_factor + local
                positions = torch.nonzero(masks[local], as_tuple=False).flatten().cpu().tolist()
                entries.append(dict(index=index, unit_id=self.unit_ids[index], source=name,
                    parent_id=UNIT_IDS[self.fine_to_coarse[index]], available=bool(evidence['present'][row, index]),
                    input_positions=positions, retained_position_count=len(positions),
                    weight=float(evidence['unit_weight'][row, index].cpu()),
                    semantic_status='contextualized input-position unit; not an isolated semantic event'))
        for j, name in enumerate(('GA', 'GV')):
            index = 6*self.split_factor+j
            entries.append(dict(index=index, unit_id=name, parent_id=name, source=name,
                available=bool(evidence['present'][row, index]), input_positions=None,
                weight=float(evidence['unit_weight'][row, index].cpu()),
                semantic_status='unchanged generated whole-description atom'))
        return entries

