import math

BANDWIDTH_BY_SIZE = ((20, (10, 20)), (64, (20, 50)), (math.inf, (60, 100)))
PRESSURE_LIMIT = 10.0
SEEN_PRESSURE = (0.15, PRESSURE_LIMIT)
HELD_OUT_PRESSURE = (PRESSURE_LIMIT, 30.0)
CAPACITY_RANGE = (25_000, 800_000)
CAPACITY_STEP = 5_000


def sample_hardware(rng, operation_count, largest_tensor, pressure_range):
    low, high = next(band for limit, band in BANDWIDTH_BY_SIZE if operation_count <= limit)
    bandwidth = rng.randint(low, high)
    ratio = math.exp(rng.uniform(*map(math.log, pressure_range)))
    capacity = round(largest_tensor / ratio / CAPACITY_STEP) * CAPACITY_STEP
    return min(max(capacity, CAPACITY_RANGE[0]), CAPACITY_RANGE[1]), bandwidth


def memory_pressure(problem):
    largest = max(w * h for w, h in zip(problem["widths"], problem["heights"]))
    return largest / problem["fast_memory_capacity"]
