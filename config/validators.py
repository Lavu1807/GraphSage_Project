def validate_positive(v: float) -> float:
    if v <= 0:
        raise ValueError("Value must be greater than zero")
    return v


def validate_probability(v: float) -> float:
    if not (0.0 <= v <= 1.0):
        raise ValueError("Value must be between 0 and 1")
    return v
