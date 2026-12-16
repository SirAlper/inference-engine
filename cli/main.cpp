// engine_cli: command-line front end of the engine.
//
//   engine_cli inspect <model.onnx>                  print the model's structure and whether it can run
//   engine_cli run <model.onnx> <test_data_dir>      run on input_N.pb, compare with output_N.pb
//   engine_cli check <model_dir>                     model.onnx against every test_data_set_* in the dir
//
// <test_data_dir> uses the ONNX test-data layout: input_0.pb, input_1.pb, ... are
// serialized TensorProtos fed to the graph inputs in order; output_0.pb, ... (optional)
// are reference outputs. tools/export_mnist_mlp.py writes this layout.
//
// An output matches its reference when no value differs by more than 1e-4 and,
// for 2-D outputs (logits), the top-5 classes of every row are the same, in order.
//
// Exit codes: 0 success, 1 error or a mismatch with the reference, 2 usage error.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <fstream>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <string>
#include <string_view>
#include <vector>

#include "graph/graph.hpp"
#include "loader/onnx_loader.hpp"
#include "ops/op.hpp"
#include "ops/registry.hpp"
#include "runtime/executor.hpp"

namespace
{
    constexpr int kExitOk = 0;
    constexpr int kExitError = 1;
    constexpr int kExitUsage = 2;

    void print_usage(std::ostream& out)
    {
        out << "usage: engine_cli inspect <model.onnx>\n"
               "       engine_cli run <model.onnx> <test_data_dir>\n"
               "       engine_cli check <model_dir>\n";
    }

    std::string join(const std::vector<std::string>& names)
    {
        std::string text;
        for(std::size_t i = 0; i < names.size(); i++)
        {
            if(i > 0)
            {
                text += ", ";
            }
            text += names[i].empty() ? "<none>" : names[i];
        }
        return text;
    }

    void print_values(std::string_view title, const std::vector<engine::ValueInfo>& values)
    {
        std::cout << title << " (" << values.size() << "):\n";
        for(const engine::ValueInfo& v : values)
        {
            std::cout << "  " << std::left << std::setw(20) << v.name << ' '
                      << std::setw(8) << engine::dtype_name(v.dtype) << ' '
                      << engine::format_dims(v.shape) << '\n';
        }
    }

    int inspect(const std::filesystem::path& path)
    {
        const engine::Model model = engine::load_onnx(path);
        const engine::Graph& graph = model.graph;

        std::cout << "Model:        " << path.filename().string() << '\n'
                  << "IR version:   " << model.ir_version << '\n'
                  << "Producer:     " << model.producer_name << ' ' << model.producer_version << '\n'
                  << "Opsets:      ";
        for(const auto& [domain, version] : model.opset_imports)
        {
            std::cout << ' ' << (domain.empty() ? "ai.onnx" : domain) << ' ' << version;
        }
        std::cout << "\nGraph:        " << graph.name << "\n\n";

        print_values("Inputs", graph.inputs);
        print_values("Outputs", graph.outputs);

        std::int64_t elements = 0;
        std::size_t bytes = 0;
        for(const auto& entry : graph.initializers)
        {
            elements += entry.second.numel();
            bytes += entry.second.nbytes();
        }
        std::cout << "Initializers: " << graph.initializers.size() << " tensors, "
                  << elements << " elements, " << bytes << " bytes\n\n";

        std::cout << "Nodes (" << graph.nodes.size() << "):\n";
        for(std::size_t i = 0; i < graph.nodes.size(); i++)
        {
            const engine::Node& node = graph.nodes[i];
            std::cout << "  [" << i << "] " << std::left << std::setw(10)
                      << (node.domain.empty() ? node.op_type : node.domain + "::" + node.op_type)
                      << " (" << join(node.inputs) << ") -> " << join(node.outputs) << '\n';
        }

        std::map<std::string, int> op_counts;
        for(const engine::Node& node : graph.nodes)
        {
            op_counts[node.op_type]++;
        }
        std::cout << "\nOperators:   ";
        for(const auto& [op, count] : op_counts)
        {
            std::cout << ' ' << op << " x" << count;
        }
        std::cout << "\n\n";

        engine::OpRegistry registry;
        engine::register_builtin_ops(registry);
        const std::vector<std::string> problems = engine::check_model(model, registry);

        if(problems.empty())
        {
            std::cout << "Support:      all " << graph.nodes.size() << " nodes supported\n";
        }
        else
        {
            std::cout << "Support:      NOT supported\n";
            for(const std::string& problem : problems)
            {
                std::cout << "  - " << problem << '\n';
            }
        }
        // Inspection itself succeeded, so the exit code is 0 either way.
        return kExitOk;
    }

    // Largest |a - b| an output may differ from its reference by. Float sums in a
    // different order differ in the last bits (about 1e-5 for the CNNs); 1e-4 is
    // well above that and far below any real bug.
    constexpr float kTolerance = 1e-4f;

    // How many top classes of a 2-D output must match the reference, in order.
    constexpr std::int64_t kTopK = 5;

    // Indices of the k largest values of each row of a contiguous 2-D float tensor, largest first.
    std::vector<std::vector<std::int64_t>> top_k_rows(const engine::Tensor& t, std::int64_t k)
    {
        const std::int64_t rows = t.shape()[0];
        const std::int64_t cols = t.shape()[1];
        k = std::min(k, cols);

        std::vector<std::vector<std::int64_t>> result;
        for(std::int64_t r = 0; r < rows; r++)
        {
            const float* row = t.data<float>() + r * cols;
            std::vector<std::int64_t> index(static_cast<std::size_t>(cols));
            for(std::int64_t c = 0; c < cols; c++)
            {
                index[static_cast<std::size_t>(c)] = c;
            }
            std::partial_sort(index.begin(), index.begin() + k, index.end(),
                              [row](std::int64_t a, std::int64_t b) { return row[a] > row[b]; });
            index.resize(static_cast<std::size_t>(k));
            result.push_back(std::move(index));
        }
        return result;
    }

    std::string format_list(const std::vector<std::int64_t>& values)
    {
        std::string text;
        for(std::int64_t v : values)
        {
            text += (text.empty() ? "" : " ") + std::to_string(v);
        }
        return "[" + text + "]";
    }

    // The outcome of comparing one output with its reference.
    struct Comparison
    {
        bool ok = true;
        std::string summary;   // one line: the difference and, for 2-D outputs, the top-k check
        std::string details;   // per-row classes, for the verbose report
    };

    Comparison compare(const engine::Tensor& actual, const engine::Tensor& expected)
    {
        Comparison result;
        if(actual.shape() != expected.shape() || actual.dtype() != expected.dtype())
        {
            result.ok = false;
            result.summary = "reference has " + std::string(engine::dtype_name(expected.dtype())) + ' ' +
                             engine::format_shape(expected.shape()) + ": MISMATCH";
            return result;
        }

        const engine::Tensor a = actual.contiguous();
        const engine::Tensor e = expected.contiguous();
        if(a.dtype() == engine::DType::Int64)
        {
            result.ok = std::equal(a.data<std::int64_t>(), a.data<std::int64_t>() + a.numel(), e.data<std::int64_t>());
            result.summary = result.ok ? "equal to reference" : "DIFFERENT from reference";
            return result;
        }

        float max_diff = 0.0f;
        for(std::int64_t i = 0; i < a.numel(); i++)
        {
            max_diff = std::max(max_diff, std::fabs(a.data<float>()[i] - e.data<float>()[i]));
        }
        result.ok = max_diff <= kTolerance;
        std::ostringstream summary;
        summary << "max |engine - reference| = " << max_diff << (result.ok ? " (ok)" : " (TOO LARGE)");

        if(a.rank() == 2 && a.shape()[1] > 0)
        {
            const auto top = top_k_rows(a, kTopK);
            const auto reference = top_k_rows(e, kTopK);
            const bool same = top == reference;
            result.ok = result.ok && same;
            summary << ", top-" << std::min(kTopK, a.shape()[1]) << (same ? " same" : " DIFFERENT");

            std::ostringstream details;
            for(std::size_t r = 0; r < top.size(); r++)
            {
                details << "    row " << r << ": " << format_list(top[r]);
                if(top[r] != reference[r])
                {
                    details << "  reference " << format_list(reference[r]);
                }
                details << '\n';
            }
            result.details = details.str();
        }
        result.summary = summary.str();
        return result;
    }

    // Runs one test-data directory (input_N.pb, optional output_N.pb) and reports it:
    // verbose prints every output, otherwise one line for the whole set.
    bool run_test_set(const engine::Executor& executor, const std::filesystem::path& data_dir, bool verbose)
    {
        const engine::Graph& graph = executor.model().graph;

        std::map<std::string, engine::Tensor> inputs;
        for(std::size_t i = 0; i < graph.inputs.size(); i++)
        {
            const auto path = data_dir / ("input_" + std::to_string(i) + ".pb");
            inputs.insert_or_assign(graph.inputs[i].name, engine::load_tensor(path));
        }

        const auto start = std::chrono::steady_clock::now();
        const std::map<std::string, engine::Tensor> outputs = executor.run(inputs);
        const std::chrono::duration<double, std::milli> elapsed = std::chrono::steady_clock::now() - start;

        if(verbose)
        {
            std::cout << "Ran " << graph.nodes.size() << " nodes in " << std::fixed << std::setprecision(3)
                      << elapsed.count() << " ms\n" << std::defaultfloat;
        }

        bool ok = true;
        std::string line;
        for(std::size_t i = 0; i < graph.outputs.size(); i++)
        {
            const engine::Tensor& out = outputs.at(graph.outputs[i].name);
            if(verbose)
            {
                std::cout << "  " << graph.outputs[i].name << ": " << engine::dtype_name(out.dtype()) << ' '
                          << engine::format_shape(out.shape()) << '\n';
            }

            const auto reference = data_dir / ("output_" + std::to_string(i) + ".pb");
            if(!std::filesystem::exists(reference))
            {
                continue;
            }
            const Comparison c = compare(out, engine::load_tensor(reference));
            ok = ok && c.ok;
            if(verbose)
            {
                std::cout << "    " << c.summary << '\n' << c.details;
            }
            else
            {
                line += (line.empty() ? "" : "; ") + c.summary;
            }
        }

        if(!verbose)
        {
            std::cout << "  " << std::left << std::setw(18) << data_dir.filename().string() << std::right
                      << std::fixed << std::setprecision(1) << std::setw(9) << elapsed.count() << " ms  "
                      << std::defaultfloat << (line.empty() ? "no reference" : line)
                      << (ok ? "  PASS" : "  FAIL") << '\n';
        }

        // labels.txt (written by tools/export_mnist_mlp.py): the true class of each input.
        std::ifstream labels_file(data_dir / "labels.txt");
        if(verbose && labels_file && graph.outputs.size() == 1)
        {
            const engine::Tensor& out = outputs.at(graph.outputs[0].name);
            if(out.rank() == 2 && out.dtype() == engine::DType::Float32)
            {
                const auto top = top_k_rows(out, 1);
                std::size_t correct = 0;
                std::int64_t label = 0;
                for(std::size_t i = 0; i < top.size() && labels_file >> label; i++)
                {
                    correct += top[i][0] == label ? 1 : 0;
                }
                std::cout << "  labels: " << correct << '/' << top.size() << " correct\n";
            }
        }
        return ok;
    }

    engine::Executor make_executor(const std::filesystem::path& model_path, const engine::OpRegistry& registry)
    {
        return engine::Executor(engine::load_onnx(model_path), registry);
    }

    int run_model(const std::filesystem::path& model_path, const std::filesystem::path& data_dir)
    {
        engine::OpRegistry registry;
        engine::register_builtin_ops(registry);
        const engine::Executor executor = make_executor(model_path, registry);

        const bool ok = run_test_set(executor, data_dir, true);
        std::cout << (ok ? "Result: PASS" : "Result: FAIL") << '\n';
        return ok ? kExitOk : kExitError;
    }

    // <model_dir>/model.onnx against every <model_dir>/test_data_set_*.
    int check_model_dir(const std::filesystem::path& model_dir)
    {
        std::vector<std::filesystem::path> sets;
        for(const auto& entry : std::filesystem::directory_iterator(model_dir))
        {
            if(entry.is_directory() && entry.path().filename().string().rfind("test_data_set_", 0) == 0)
            {
                sets.push_back(entry.path());
            }
        }
        if(sets.empty())
        {
            throw std::runtime_error("no test_data_set_* directories in " + model_dir.string());
        }
        std::sort(sets.begin(), sets.end());

        engine::OpRegistry registry;
        engine::register_builtin_ops(registry);
        const engine::Executor executor = make_executor(model_dir / "model.onnx", registry);
        std::cout << "Model: " << (model_dir / "model.onnx").string() << " (" << executor.model().graph.nodes.size()
                  << " nodes)\n";

        std::size_t passed = 0;
        for(const auto& set : sets)
        {
            passed += run_test_set(executor, set, false) ? 1 : 0;
        }

        const bool ok = passed == sets.size();
        std::cout << "Result: " << (ok ? "PASS" : "FAIL") << " (" << passed << '/' << sets.size() << " sets)\n";
        return ok ? kExitOk : kExitError;
    }
}

int main(int argc, char** argv)
{
    const std::vector<std::string_view> args(argv + 1, argv + argc);

    try
    {
        if(args.size() == 2 && args[0] == "inspect")
        {
            return inspect(std::filesystem::path(args[1]));
        }
        if(args.size() == 3 && args[0] == "run")
        {
            return run_model(std::filesystem::path(args[1]), std::filesystem::path(args[2]));
        }
        if(args.size() == 2 && args[0] == "check")
        {
            return check_model_dir(std::filesystem::path(args[1]));
        }
    }
    catch(const std::exception& e)
    {
        std::cerr << "error: " << e.what() << '\n';
        return kExitError;
    }

    print_usage(std::cerr);
    return kExitUsage;
}
