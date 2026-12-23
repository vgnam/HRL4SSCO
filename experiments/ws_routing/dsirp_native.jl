# Julia 1.8.5. Keep the authors' instance reader and scoring loop unchanged.
using JSON, Statistics, Distributions
const upstream = normpath(@__DIR__, "../../InferOpt_DSIRP")
src(file) = read(joinpath(upstream, "src", file), String)
function native_function(file, name)
    body = replace(src(file), "\r\n" => "\n")
    start = first(findfirst("function " * name * "(", body))
    stop = last(findnext("\nend", body, start))
    include_string(@__MODULE__, body[start:stop], file)
end
# Exclude the solver imports and commercial solver initialization.
for line in eachline(joinpath(upstream, "src", "auxiliar.jl"))
    if startswith(line, "FloatFromAny(") || startswith(line, "single_g(")
        include_string(@__MODULE__, line)
    end
end
native_function("auxiliar.jl", "fix_index")
include(joinpath(upstream, "src", "sirp_model.jl"))
native_function("evaluation_benchmark.jl", "evaluate_rolling_horizon")

function original_instance(name)
    inst = IRPInstance()
    readInstance(joinpath(upstream, "instances", name * ".json"),
                 String(first(split(name, "-"))), inst; penalty_inv=200., K=1)
    inst
end

function export_data(out)
    mkpath(out)
    skipped = String[]
    for file in sort(readdir(joinpath(upstream, "instances")))
        endswith(file, ".json") || continue
        name = splitext(file)[1]
        inst = try
            original_instance(name)
        catch e
            if startswith(name,"uniform-") && e isa KeyError && e.key == "mean_demand"
                push!(skipped, name)
                continue
            end
            rethrow()
        end
        ids = 2:inst.n
        data = Dict("name"=>name, "cap"=>inst.v_cap,
            "xy"=>[[inst.vertices[i].x, inst.vertices[i].y] for i in 1:inst.n],
            "dist"=>[[inst.distances[i][j] for j in 1:inst.n] for i in 1:inst.n],
            "initial"=>[inst.start_inventory[i] for i in ids],
            "maximum"=>[inst.max_inventory[i] for i in ids],
            "hold"=>[inst.holding_cost[i] for i in ids],
            "penalty"=>[inst.penalty_cost[i] for i in ids],
            "hist"=>[inst.demands_hist[i] for i in ids],
            "test"=>[inst.demands_test[i][1:10] for i in ids])
        if inst.nb_features > 0
            data["context_hist"] = [[row["features"] for row in inst.samples_hist[i]] for i in ids]
            data["context_test"] = [[row["features"] for row in inst.samples_test[i][1:10]] for i in ids]
        end
        open(joinpath(out, file), "w") do io
            JSON.print(io, data)
        end
        println(name)
    end
    open(joinpath(out, "missing_mean_demand.txt"), "w") do io
        foreach(name -> println(io, name), skipped)
    end
    println("Skipped ", length(skipped), " uniform instances missing mean_demand")
end

# Only replace the optimizer. The native evaluator consumes its first-stage
# edge matrix. External customer numbers 1:n map to Julia vertices 2:n+1.
const queue = Any[]
function sirp_solver(problem, indices)
    row = popfirst!(queue)
    route = Int.(row["route"])
    @assert length(unique(route)) == length(route)
    @assert all(i -> 1 <= i < problem.n, route)
    used = sum((problem.max_inventory[i+1] - problem.start_inventory[i+1] for i in route); init=0.)
    @assert used <= problem.v_cap + 1e-8
    @assert isapprox(used, row["load"]; atol=1e-8)
    edges = zeros(Int, problem.n+1, problem.n+1, 1)
    if !isempty(route)
        path = [1; route .+ 1; problem.n+1]
        for (a,b) in zip(path[1:end-1],path[2:end])
            edges[a,b,1] = edges[b,a,1] = 1
        end
    end
    edges
end

function replay(out)
    checks = []
    for row in JSON.parsefile(joinpath(out,"test.json"))
        inst = original_instance(row["instance"])
        @assert length(row["days"]) == 10
        append!(queue, row["days"])
        # Forecast fields computed by the upstream loop are ignored by the replay solver.
        _, h, p, d, _ = evaluate_rolling_horizon(inst; demand="test", horizon=10)
        @assert isempty(queue)
        err = maximum(abs.([h, p, d, h+p+d] .- [row[k] for k in ["holding","shortage","travel","cost"]]))
        @assert err < 1e-7
        push!(checks, Dict("instance"=>row["instance"], "holding"=>h, "shortage"=>p,
                           "travel"=>d, "cost"=>h+p+d, "max_abs_error"=>err))
    end
    @assert length(unique(r["instance"] for r in checks)) == 30
    open(joinpath(out, "julia_replay.json"), "w") do io
        JSON.print(io, checks, 2)
    end
    println("Native scores verified on ",length(checks)," instances. Max component error ",maximum(r["max_abs_error"] for r in checks))
end
ARGS[1] == "export" ? export_data(ARGS[2]) : replay(ARGS[2])
