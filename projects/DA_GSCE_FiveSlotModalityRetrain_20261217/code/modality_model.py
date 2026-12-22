# -*- coding: utf-8 -*-
'''Matched availability masks around the unchanged five-slot 320 -> 77 receiver.

Python 3.8 / Torch 1.9 compatible.  The factory receives the genuine
CompleteReceiver class from this package's vendored source.  No label or ID is
read and no new parameter is registered.  GA/GV are associated description
fields; their names do not prove single-modality generator conditioning.
'''
import hashlib
import torch

SOURCE_ORDER = ('T', 'A', 'V', 'GA', 'GV')
MODALITY_ARMS = ('all_sources', 'without_T', 'without_A_and_GA', 'without_V_and_GV')
SOURCE_MASKS = {
    'all_sources': (True, True, True, True, True),
    'without_T': (False, True, True, True, True),
    'without_A_and_GA': (True, False, True, False, True),
    'without_V_and_GV': (True, True, False, True, False),
}


def mask_modality_inputs(batch, modality_arm):
    '''Apply the same declared availability operation during TRAIN and VALID.

    Original tensors are never mutated.  Keeping source values while masking
    availability is intentional: the original encoders sanitize absent inputs,
    use a safe dummy for wholly empty attention, then zero all formed outputs.
    '''
    if modality_arm not in SOURCE_MASKS:
        raise ValueError('Unknown modality arm: ' + str(modality_arm))
    if modality_arm == 'all_sources':
        return batch
    b = dict(batch)
    if modality_arm == 'without_T':
        if 'attention_mask' not in batch:
            raise KeyError('attention_mask is required for without_T')
        b['attention_mask'] = torch.zeros_like(batch['attention_mask'])
        for key in ('text_content_mask', 'text_evidence_mask'):
            if key in batch:
                b[key] = torch.zeros_like(batch[key])
    else:
        source = 'audio' if modality_arm == 'without_A_and_GA' else 'vision'
        key = source + '_mask'
        if key not in batch:
            raise KeyError(key + ' is required')
        if 'description_available' not in batch:
            raise KeyError('description_available is required')
        available = batch['description_available']
        if available.ndim != 2 or available.shape[1] != 2:
            raise ValueError('description_available must be [B,2]')
        b[key] = torch.zeros_like(batch[key])
        b['description_available'] = available.clone()
        b['description_available'][:, 0 if source == 'audio' else 1] = False
    return b


def state_tensor_sha256(model, names=None):
    '''Digest values, names, shapes and dtypes without consuming RNG state.'''
    state = model.state_dict()
    selected = sorted(state) if names is None else sorted(names)
    h = hashlib.sha256()
    for name in selected:
        if name not in state:
            raise KeyError(name)
        value = state[name].detach().cpu().contiguous()
        h.update(name.encode('utf-8'))
        h.update(str(tuple(value.shape)).encode('ascii'))
        h.update(str(value.dtype).encode('ascii'))
        h.update(value.numpy().tobytes(order='C'))
    return h.hexdigest()


def make_modality_receiver_class(parent):
    '''Wrap an actual CompleteReceiver while retaining its plain_concat path.

    Legacy CompleteReceiver uses constructor head_width=128 to select the
    registered construction sequence, and then replaces that temporary head
    with its fixed 320-to-77 plain_concat head.  We preserve that sequence so
    all shared parameters and RNG consumption match the accepted model.
    The public wrapper also accepts head_width=77 as the actual-width spelling.
    '''
    class FiveSlotModalityReceiver(parent):
        def __init__(self, *args, modality_arm='all_sources', modality_variant=None, **kwargs):
            if modality_variant is not None:
                if modality_arm != 'all_sources' and modality_arm != modality_variant:
                    raise ValueError('Conflicting modality_arm and modality_variant')
                modality_arm = modality_variant
            if modality_arm not in SOURCE_MASKS:
                raise ValueError('Unknown modality arm: ' + str(modality_arm))
            if kwargs.get('arm', 'plain_concat') != 'plain_concat':
                raise ValueError('Matched modality trials require parent arm plain_concat')
            width = kwargs.get('head_width', 128)
            if width not in (77, 128):
                raise ValueError('Only the registered 320-to-77 head is supported')
            kwargs['arm'] = 'plain_concat'
            kwargs['head_width'] = 128
            super().__init__(*args, **kwargs)
            if self.arm != 'plain_concat':
                raise AssertionError('Parent prediction path changed')
            if self.blackbox[0].in_features != 320 or self.blackbox[0].out_features != 77:
                raise AssertionError('Expected original 320-to-77 prediction head')
            self.modality_arm = modality_arm
            self.modality_variant = modality_arm
            self.config.update(
                input_variant=modality_arm,
                modality_arm=modality_arm,
                modality_variant=modality_arm,
                source_order=list(SOURCE_ORDER),
                declared_source_mask=list(SOURCE_MASKS[modality_arm]),
                parent_arm='plain_concat',
                constructor_head_width_legacy=128,
                actual_head_width=77,
                head_hidden=77,
                readout_input_width=320,
                same_registered_parameters=True,
                availability_operation='before form_evidence in both training and evaluation',
                source_bundle_semantics='associated supplied fields; not proof of generator modality purity',
                GR_used=False,
            )

        def masked_batch(self, batch):
            return mask_modality_inputs(batch, self.modality_arm)

        def form_evidence(self, batch, force_alpha=None):
            # self.arm must remain plain_concat: the parent's forward selects
            # the five-slot prediction path using that attribute.
            return super().form_evidence(self.masked_batch(batch), force_alpha=force_alpha)

        def parameter_report(self):
            report = super().parameter_report()
            report.update(modality_arm=self.modality_arm, modality_variant=self.modality_variant, parent_arm=self.arm,
                          readout_input_width=320, readout_hidden_width=77,
                          declared_source_mask=list(SOURCE_MASKS[self.modality_arm]))
            return report

    FiveSlotModalityReceiver.__name__ = 'FiveSlotModalityReceiver'
    FiveSlotModalityReceiver.__qualname__ = 'FiveSlotModalityReceiver'
    return FiveSlotModalityReceiver
