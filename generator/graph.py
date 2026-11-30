NATIVE = 128


class Graph:
    def __init__(self, costs):
        self.costs = costs
        self.shapes = []
        self.inputs = []
        self.outputs = []
        self.base_costs = []
        self.op_types = []

    def tensor(self, height, width):
        if height % NATIVE or width % NATIVE:
            raise ValueError(f"tensor {height}x{width} is not a multiple of {NATIVE}")
        self.shapes.append((height, width))
        return len(self.shapes) - 1

    def height(self, tensor):
        return self.shapes[tensor][0]

    def width(self, tensor):
        return self.shapes[tensor][1]

    def matmul(self, left, right):
        (rows, inner), (depth, cols) = self.shapes[left], self.shapes[right]
        if inner != depth:
            raise ValueError(f"MatMul {rows}x{inner} @ {depth}x{cols} has mismatched inner dimensions")
        return self._operation("MatMul", "matmul", (left, right), (rows, cols))

    def linear(self, source, width):
        return self.matmul(source, self.tensor(self.width(source), width))

    def pointwise(self, role, *sources):
        if len(set(sources)) != len(sources):
            raise ValueError("Pointwise inputs must be distinct tensors")
        if len({self.shapes[t] for t in sources}) != 1:
            raise ValueError("Pointwise inputs must share one shape")
        return self._operation("Pointwise", role, sources, self.shapes[sources[0]])

    def merge(self, sources):
        sources = list(sources)
        while len(sources) > 1:
            sources = [self.pointwise("merge", *sources[i:i + 2]) if i + 1 < len(sources) else sources[i]
                       for i in range(0, len(sources), 2)]
        return sources[0]

    def operation_count(self):
        return len(self.op_types)

    def largest_tensor(self):
        return max(h * w for h, w in self.shapes)

    def problem(self, capacity, bandwidth):
        return dict(
            widths=[w for _, w in self.shapes],
            heights=[h for h, _ in self.shapes],
            inputs=self.inputs,
            outputs=self.outputs,
            base_costs=self.base_costs,
            op_types=self.op_types,
            fast_memory_capacity=capacity,
            slow_memory_bandwidth=bandwidth,
            native_granularity=[NATIVE, NATIVE],
        )

    def _operation(self, kind, role, sources, shape):
        output = self.tensor(*shape)
        self.inputs.append(list(sources))
        self.outputs.append([output])
        self.base_costs.append(self.costs[role])
        self.op_types.append(kind)
        return output
