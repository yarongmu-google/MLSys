// Sanity-check bridge for M5 (#24): exposes Team Vinci's TileSimulator
// (external/vinci, commit dde1a9f, Apache License 2.0) to Python, so the port in
// scheduling/beam.py can be run with their own cost model and compared with their
// binary. M5 itself never uses this: it scores everything through our evaluator.
// Built by scripts/setup_vinci.py into external/vinci/build/libvinci_sim.so.
#include "graph_utils.h"
#include "json.hpp"
#include "search_types.h"
#include "tile_simulator.h"

#include <vector>

using json = nlohmann::json;

namespace {

struct Context {
	solver::GraphInfo graph;
};

// Same fields as their problem_io.cpp read_problem, from a JSON string.
mlsys::Problem parse_problem(const json &j) {
	mlsys::Problem p;
	const auto widths = j.at("widths").get<std::vector<int64_t>>();
	const auto heights = j.at("heights").get<std::vector<int64_t>>();
	p.tensors.resize(widths.size());
	for (size_t i = 0; i < widths.size(); ++i) {
		p.tensors[i].width = widths[i];
		p.tensors[i].height = heights[i];
	}
	p.ops.resize(j.at("inputs").size());
	for (size_t i = 0; i < p.ops.size(); ++i) {
		p.ops[i].inputs = j.at("inputs")[i].get<std::vector<size_t>>();
		p.ops[i].outputs = j.at("outputs")[i].get<std::vector<size_t>>();
		p.ops[i].base_cost = j.at("base_costs")[i].get<int64_t>();
		p.ops[i].op_type = j.at("op_types")[i].get<std::string>();
	}
	p.fast_memory_capacity = j.at("fast_memory_capacity").get<int64_t>();
	p.slow_memory_bandwidth = j.at("slow_memory_bandwidth").get<int64_t>();
	p.native_granularity.width = j.at("native_granularity")[0].get<int64_t>();
	p.native_granularity.height = j.at("native_granularity")[1].get<int64_t>();
	p.native_granularity.depth = 1;
	return p;
}

} // namespace

extern "C" {

void *vinci_create(const char *problem_json) {
	try {
		return new Context{solver::GraphInfo(parse_problem(json::parse(problem_json)))};
	} catch (...) {
		return nullptr;
	}
}

void vinci_destroy(void *context) {
	delete static_cast<Context *>(context);
}

// Request: {"covered": [...], "stored": [...], "resident": [...], "kind": int,
// "tip": op, "ops": [...], "tile": [w, h, k], "retain": [...], "order": [...]}.
// Returns the subgraph latency their simulator computes, -1 if it does not fit
// in fast memory, or -2 on a malformed request.
double vinci_simulate(void *context, const char *request_json) {
	try {
		const auto &graph = static_cast<Context *>(context)->graph;
		const json r = json::parse(request_json);
		solver::ScheduleState state;
		state.covered_ops.assign(graph.problem().ops.size(), false);
		state.stored_tensors.assign(graph.problem().tensors.size(), false);
		state.resident_tensors.assign(graph.problem().tensors.size(), false);
		for (size_t op : r.at("covered").get<std::vector<size_t>>())
			state.covered_ops.at(op) = true;
		for (size_t t : r.at("stored").get<std::vector<size_t>>())
			state.stored_tensors.at(t) = true;
		for (size_t t : r.at("resident").get<std::vector<size_t>>())
			state.resident_tensors.at(t) = true;

		solver::Candidate candidate;
		candidate.kind = static_cast<solver::CandidateType>(r.at("kind").get<int>());
		candidate.tip_op = r.at("tip").get<size_t>();
		candidate.ops = r.at("ops").get<std::vector<size_t>>();
		const mlsys::Granularity tile{r.at("tile")[0].get<int64_t>(), r.at("tile")[1].get<int64_t>(),
									  r.at("tile")[2].get<int64_t>()};
		// As in their cost_model.cpp: boundary outputs and external inputs by their rules.
		solver::TileSimulator simulator(graph, state, candidate, graph.subset_external_inputs(candidate.ops),
										graph.subset_boundary_outputs(candidate.ops),
										graph.single_output(candidate.tip_op), tile,
										r.at("retain").get<std::vector<size_t>>());
		const auto result = simulator.simulate(r.at("order").get<std::vector<int64_t>>());
		return result.has_value() ? result->latency : -1.0;
	} catch (...) {
		return -2.0;
	}
}

} // extern "C"
