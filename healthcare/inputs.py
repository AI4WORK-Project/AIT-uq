"""Resolve explicit CSV inputs without copying or modifying source datasets."""

from pathlib import Path

from healthcare.data import DATA_DIR, resolve_dataset_path


def csv_inputs(dataset, supplied=None, data_dir=DATA_DIR):
    names = ["healthcare", "education"] if dataset == "both" else [dataset]
    supplied = [Path(path).resolve() for path in (supplied or [])]
    if supplied and len(supplied) == 1 and supplied[0].is_dir():
        data_dir, supplied = supplied[0], []
    if not supplied:
        return {name: resolve_dataset_path(name, data_dir) for name in names}
    if len(names) == 1 and len(supplied) == 1:
        return {names[0]: resolve_dataset_path(names[0], path=supplied[0])}
    result = {}
    for path in supplied:
        matching = [name for name in names if name in path.name.lower()]
        if len(matching) != 1 or matching[0] in result:
            raise ValueError("For both datasets provide one healthcare CSV and one education CSV")
        result[matching[0]] = resolve_dataset_path(matching[0], path=path)
    if set(result) != set(names):
        raise ValueError("Need one source CSV for each selected dataset")
    return result
