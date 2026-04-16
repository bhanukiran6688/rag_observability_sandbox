from uuid import uuid4


def generate_request_id() -> str:
    return f"req_{uuid4().hex}"


def generate_run_id() -> str:
    return f"run_{uuid4().hex}"
