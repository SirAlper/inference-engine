// engine_cli: command-line front end of the engine.
//
//   engine_cli inspect <model.onnx>                  print the model's structure and whether it can run
//   engine_cli run <model.onnx> <test_data_dir>      run on input_N.pb, compare with output_N.pb
//
// <test_data_dir> uses the ONNX test-data layout: input_0.pb, input_1.pb, ... are
// serialized TensorProtos fed to the graph inputs in order; output_0.pb, ... (optional)
// are reference outputs. tools/export_mnist_mlp.py writes this layout.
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
               "       engine_cli run <model.onnx> <test_data_dir>\n";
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

    // Largest |a - b| the run may differ from the reference by. Float sums in a
    // different order differ in the last bits; 1e-4 is far above that and far
    // below any real bug.
    constexpr float kTolerance = 1e-4f;

    // Index of the largest value in each row of a contiguous 2-D float tensor.
    std::vector<std::int64_t> argmax_rows(const engine::Tensor& t)
    {
        const std::int64_t rows = t.shape()[0];
        const std::int64_t cols = t.shape()[1];
        const float* p = t.data<float>();

        std::vector<std::int64_t> classes;
        for(std::int64_t r = 0; r < rows; r++)
        {
            const float* row = p + r * cols;
            classes.push_back(std::max_element(row, row + cols) - row);
        }
        return classes;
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

    // Prints the comparison and returns whether the output matches the reference.
    bool compare(const engine::Tensor& actual, const engine::Tensor& expected)
    {
        if(actual.shape() != expected.shape() || actual.dtype() != expected.dtype())
        {
            std::cout << "    reference has " << engine::dtype_name(expected.dtype()) << ' '
                      << engine::format_shape(expected.shape()) << ": MISMATCH\n";
            return false;
        }

        const engine::Tensor a = actual.contiguous();
        const engine::Tensor e = expected.contiguous();
        if(a.dtype() == engine::DType::Int64)
        {
            const bool equal = std::equal(a.data<std::int64_t>(), a.data<std::int64_t>() + a.numel(),
                                          e.data<std::int64_t>());
            std::cout << "    reference: " << (equal ? "equal" : "DIFFERENT") << '\n';
            return equal;
        }

        float max_diff = 0.0f;
        for(std::int64_t i = 0; i < a.numel(); i++)
        {
            max_diff = std::max(max_diff, std::fabs(a.data<float>()[i] - e.data<float>()[i]));
        }
        bool ok = max_diff <= kTolerance;
        std::cout << "    max |engine - reference| = " << max_diff << (ok ? " (ok)" : " (TOO LARGE)") << '\n';

        if(a.rank() == 2)
        {
            const std::vector<std::int64_t> classes = argmax_rows(a);
            const std::vector<std::int64_t> reference = argmax_rows(e);
            std::cout << "    classes:   " << format_list(classes) << '\n'
                      << "    reference: " << format_list(reference)
                      << (classes == reference ? " (same)" : " (DIFFERENT)") << '\n';
            ok = ok && classes == reference;
        }
        return ok;
    }

    int run_model(const std::filesystem::path& model_path, const std::filesystem::path& data_dir)
    {
        engine::OpRegistry registry;
        engine::register_builtin_ops(registry);
        const engine::Executor executor(engine::load_onnx(model_path), registry);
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

        std::cout << "Ran " << graph.nodes.size() << " nodes in " << std::fixed << std::setprecision(3)
                  << elapsed.count() << " ms\n" << std::defaultfloat;

        bool ok = true;
        for(std::size_t i = 0; i < graph.outputs.size(); i++)
        {
            const engine::Tensor& out = outputs.at(graph.outputs[i].name);
            std::cout << "  " << graph.outputs[i].name << ": " << engine::dtype_name(out.dtype()) << ' '
                      << engine::format_shape(out.shape()) << '\n';

            const auto reference = data_dir / ("output_" + std::to_string(i) + ".pb");
            if(std::filesystem::exists(reference))
            {
                ok = compare(out, engine::load_tensor(reference)) && ok;
            }
        }

        // labels.txt (written by tools/export_mnist_mlp.py): the true class of each input.
        std::ifstream labels_file(data_dir / "labels.txt");
        if(labels_file && graph.outputs.size() == 1)
        {
            const engine::Tensor& out = outputs.at(graph.outputs[0].name);
            if(out.rank() == 2 && out.dtype() == engine::DType::Float32)
            {
                const std::vector<std::int64_t> classes = argmax_rows(out);
                std::size_t correct = 0;
                std::int64_t label = 0;
                for(std::size_t i = 0; i < classes.size() && labels_file >> label; i++)
                {
                    correct += classes[i] == label ? 1 : 0;
                }
                std::cout << "  labels: " << correct << '/' << classes.size() << " correct\n";
            }
        }

        std::cout << (ok ? "Result: PASS" : "Result: FAIL") << '\n';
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
    }
    catch(const std::exception& e)
    {
        std::cerr << "error: " << e.what() << '\n';
        return kExitError;
    }

    print_usage(std::cerr);
    return kExitUsage;
}
