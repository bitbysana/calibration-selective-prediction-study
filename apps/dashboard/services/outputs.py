import json

import constants


def read_result(name):
    path = constants.RESULTS_DIR / name

    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
