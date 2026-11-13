"""Shared model-family and preprocessing routing for saved configurations."""


def model_family(model_name):
    """Return the model family for a base name or an ON/OFF configuration."""
    family, separator, configuration = model_name.partition('_')
    if family not in {'LR', 'LSVC', 'XGB', 'RF', 'MLP'} or (
        separator and configuration not in {'OFF', 'ON'}
    ):
        raise ValueError(f'Unknown model configuration: {model_name!r}')
    return family


def requires_scaling(model_name):
    """Identify models fitted on standardized features."""
    return model_family(model_name) in {'LR', 'LSVC', 'MLP'}
