MATMUL_COSTS = (800, 1000, 2000, 3000, 4000, 5000)

POINTWISE_COSTS = dict(
    activation=(200,),
    gate=(200, 300),
    norm=(200, 300),
    softmax=(300, 500),
    residual=(300, 500),
    merge=(100, 200, 300),
    elementwise=(500, 800, 1000, 1500),
)


def sample_costs(rng):
    costs = {role: rng.choice(choices) for role, choices in POINTWISE_COSTS.items()}
    costs["matmul"] = rng.choice(MATMUL_COSTS)
    return costs
