"""Conditional encoder12 trainability policy; registered prediction model unchanged.

No constructor, tensor, module, forward, or checkpoint format replacement.
Call after the original constructor and before optimizer/registry or restoration.
"""
REQUIRED_SIX_CASES=('slow_head','lower_head','ema','ordinal7','hybrid_mse','text_view_aux')


def validate_conditional_plan(plan):
    if plan.get('schema')!='MOSI_LOCAL_STAGE4_CONDITIONAL_LAST12_V1' or plan.get('TEST_used') is not False:
        raise ValueError('Use the registered conditional stage4 TRAIN/VALID plan')
    activation=plan.get('activation',{})
    if not(activation.get('root_authorized') is True and activation.get('all_six_registered_cases_complete') is True and
           activation.get('qualifier_count')==0 and activation.get('completed_cases')==list(REQUIRED_SIX_CASES)):
        raise ValueError('Stage4 requires root authorization after six complete cases with no qualifier')
    if plan.get('base_raw') not in ('slow_head','lower_head'):
        raise ValueError('Stage4 base must be the preregistered best stage1 raw arm')


def expected_initial_for_seed(plan,seed_value):
    if seed_value not in plan.get('seeds',[2026]):raise ValueError('Seed outside declared plan')
    receipt=plan.get('expected_initial_state_SHA256')
    if isinstance(receipt,dict):expected=receipt.get(str(seed_value))
    else:
        if plan.get('seeds',[2026])!=[2026] or seed_value!=2026:
            raise ValueError('Scalar initial receipt is only for seed2026 screening')
        expected=receipt
    if not isinstance(expected,str) or len(expected)!=64 or any(c not in '0123456789abcdef' for c in expected):
        raise ValueError('Missing/invalid per-seed initial SHA256')
    return expected


def apply_last12_blocks(model):
    """Expand original last4 flags to all twelve encoder blocks, retaining hook.

    Existing train() uses last_trainable_layers to eval the frozen encoder prefix;
    prefix length is now0, with embeddings/pooler still explicitly frozen/eval.
    Never call the original _configure_trainability(), which would refreeze all
    encoder blocks for an unknown bert_trainable string.
    """
    layers=list(model.bert.encoder.layer)
    if len(layers)!=12 or model.arm!='plain_concat' or float(model.scale)!=3.:
        raise ValueError('Require the original twelve-block native MOSI receiver')
    if model.bert_trainable not in ('last4','last12_blocks'):
        raise ValueError('Policy must follow the original last4 construction')
    if not model.gradient_checkpointing or getattr(model,'_input_grad_handle',None) is None:
        raise ValueError('Retain original enabled gradient checkpointing and input-grad hook')
    registered=sum(p.numel() for p in model.parameters())
    before=sum(p.numel() for p in model.parameters() if p.requires_grad)
    previous=model.config.get('last12_scope_policy',{})
    baseline=previous.get('baseline_last4_trainable_parameters',before)
    handle=model._input_grad_handle
    for p in model.bert.parameters():p.requires_grad_(False)
    for layer in layers:
        for p in layer.parameters():p.requires_grad_(True)
    model.bert_trainable='last12_blocks';model.last_trainable_layers=12
    trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)
    report=dict(name='last12_blocks',registered_parameters=registered,
                baseline_last4_trainable_parameters=baseline,trainable_parameters=trainable,
                added_trainable_parameters=trainable-baseline,trainable_encoder_blocks=12,
                frozen_encoder_prefix_blocks=0,embeddings_frozen_eval=True,pooler_frozen_eval=True,
                checkpoint_input_hook_preserved=True,new_parameters=0,new_fusion_modules=0)
    model.config.update(bert_trainable='last12_blocks',last_trainable_layers=12,
                        frozen_BERT_prefix_eval=True,frozen_encoder_prefix_blocks=0,
                        frozen_BERT_prefix_strategy='embeddings and pooler frozen/eval; encoder prefix0; all12blocks train',
                        last12_scope_policy=report)
    model.train(model.training)
    if model._input_grad_handle is not handle:raise AssertionError('Input-grad hook changed')
    return report


def name_encoder12_optimizer_groups(groups):
    """Rename metadata only, retaining parameter lists, rates and decay verbatim."""
    changed=0
    for group in groups:
        if group['name'].startswith('bert_last4'):
            group['name']='bert_encoder12'+group['name'][len('bert_last4'):];changed+=1
    if not changed:raise ValueError('Expected the existing BERT-prefix optimizer group')
    return groups
