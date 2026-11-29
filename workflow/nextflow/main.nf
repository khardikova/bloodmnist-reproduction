nextflow.enable.dsl = 2

params.root_shell = null
params.python_shell = null

process VERIFY_DATA {
    output:
    path 'data.json'

    script:
    """
    ${params.python_shell} ${params.root_shell}/scripts/workflow_stage.py data --engine nextflow
    cp ${params.root_shell}/results/workflow-state/data.json data.json
    """
}

process VERIFY_CHECKPOINTS {
    output:
    path 'checkpoints.json'

    script:
    """
    ${params.python_shell} ${params.root_shell}/scripts/workflow_stage.py checkpoints --engine nextflow
    cp ${params.root_shell}/results/workflow-state/checkpoints.json checkpoints.json
    """
}

process TEST_METRICS_AND_REPORT {
    output:
    path 'tests.json'

    script:
    """
    ${params.python_shell} ${params.root_shell}/scripts/workflow_stage.py tests --engine nextflow
    cp ${params.root_shell}/results/workflow-state/tests.json tests.json
    """
}

process EVALUATE_RELEASED {
    input:
    path data_receipt
    path checkpoint_receipt
    path test_receipt

    output:
    path 'evaluate.json'

    script:
    """
    ${params.python_shell} ${params.root_shell}/scripts/workflow_stage.py evaluate --engine nextflow
    cp ${params.root_shell}/results/workflow-state/evaluate.json evaluate.json
    """
}

process RENDER_REPORT {
    input:
    path evaluation_receipt

    output:
    path 'report.json'

    script:
    """
    ${params.python_shell} ${params.root_shell}/scripts/workflow_stage.py report --engine nextflow
    cp ${params.root_shell}/results/workflow-state/report.json report.json
    """
}

workflow {
    if (!params.root_shell || !params.python_shell) {
        error 'Launch with pixi run run-nextflow or pixi run compare-workflows.'
    }
    VERIFY_DATA()
    VERIFY_CHECKPOINTS()
    TEST_METRICS_AND_REPORT()
    EVALUATE_RELEASED(VERIFY_DATA.out, VERIFY_CHECKPOINTS.out, TEST_METRICS_AND_REPORT.out)
    RENDER_REPORT(EVALUATE_RELEASED.out)
}
