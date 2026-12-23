"""Readiness decisions only: never a clinical evaluator or training dispatcher."""
REQUIRED_ACTUAL_EVIDENCE=['subject_identity_attested',
    'actual_ancestor_lineage_verified','independent_reader_locks','adjudication_complete','clinical_schema_signed',
    'external_patient_independence_verified','prediction_model_input_lock_verified','task_condition_declared']
ROUTES={
    'legacy_cached_conditional':{'actions':['formal_G04_evaluation'],'extra':[]},
    'fixed_current_new_inference':{'actions':['new_inference','formal_G04_evaluation'],'extra':['deployment_autoROI_verified','anchor_contract_signed']},
    'strict_rebuilt_end_to_end':{'actions':['training','new_inference','formal_G04_evaluation'],'extra':['anchor_contract_signed','fold_scoped_autoROI_actual','deployment_autoROI_verified']},
}

def assess_stage20(evidence,authorizations,route='legacy_cached_conditional'):
    if route not in ROUTES:raise ValueError('Unknown evaluation route')
    spec=ROUTES[route]
    missing=[key for key in REQUIRED_ACTUAL_EVIDENCE+spec['extra'] if evidence.get(key) is not True]
    denied=[key for key in spec['actions'] if authorizations.get(key) is not True]
    # No number of engineering tests or synthetic receipts can fill clinical evidence.
    return {'route':route,'stage20_formal_evaluation_ready':not missing and not denied,'missing_actual_evidence':missing,
        'unauthorized_actions':denied,'new_training_executed':0,'new_inference_executed':0,
        'formal_evaluation_executed':False,'claim':'READINESS_CHECK_ONLY_NOT_STAGE20_COMPLETION'}
