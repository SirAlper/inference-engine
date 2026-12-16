#include "graph/graph.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <string>
#include <vector>

namespace
{
    using Order = std::vector<std::size_t>;

    engine::Node node(const std::string& name, const std::vector<std::string>& inputs,
                      const std::vector<std::string>& outputs)
    {
        engine::Node n;
        n.name = name;
        n.op_type = "Op";
        n.inputs = inputs;
        n.outputs = outputs;
        return n;
    }

    // A graph with one input "x" and the given nodes.
    engine::Graph graph_of(std::vector<engine::Node> nodes)
    {
        engine::Graph g;
        g.inputs.push_back(engine::ValueInfo{"x", engine::DType::Float32, std::nullopt});
        g.initializers.insert_or_assign("w", engine::Tensor({1}, engine::DType::Float32));
        g.nodes = std::move(nodes);
        return g;
    }

    std::string error_of(const engine::Graph& g)
    {
        try
        {
            engine::topological_order(g);
        }
        catch(const engine::GraphError& e)
        {
            return e.what();
        }
        return "";
    }
}

TEST(TopologicalOrderTest, SortedGraphKeepsFileOrder)
{
    const engine::Graph g = graph_of({node("a", {"x", "w"}, {"h"}),
                                      node("b", {"h"}, {"y"})});

    EXPECT_EQ(engine::topological_order(g), (Order{0, 1}));
}

TEST(TopologicalOrderTest, ReversedChainIsSorted)
{
    const engine::Graph g = graph_of({node("c", {"h2"}, {"y"}),
                                      node("b", {"h1"}, {"h2"}),
                                      node("a", {"x"}, {"h1"})});

    EXPECT_EQ(engine::topological_order(g), (Order{2, 1, 0}));
}

TEST(TopologicalOrderTest, DiamondRunsReadyNodesByLowestIndex)
{
    //      a
    //     / \
    //    b   c
    //     \ /
    //      d        listed in the file as d, c, b, a
    const engine::Graph g = graph_of({node("d", {"hb", "hc"}, {"y"}),
                                      node("c", {"ha"}, {"hc"}),
                                      node("b", {"ha"}, {"hb"}),
                                      node("a", {"x"}, {"ha"})});

    // After a (3), both c (1) and b (2) are ready; the lower index goes first.
    EXPECT_EQ(engine::topological_order(g), (Order{3, 1, 2, 0}));
}

TEST(TopologicalOrderTest, ValueReadTwiceBySameNode)
{
    const engine::Graph g = graph_of({node("square", {"h", "h"}, {"y"}),
                                      node("a", {"x"}, {"h"})});

    EXPECT_EQ(engine::topological_order(g), (Order{1, 0}));
}

TEST(TopologicalOrderTest, OmittedOptionalInputIsIgnored)
{
    const engine::Graph g = graph_of({node("a", {"x", "", "w"}, {"y"})});

    EXPECT_EQ(engine::topological_order(g), (Order{0}));
}

TEST(TopologicalOrderTest, EmptyGraph)
{
    EXPECT_TRUE(engine::topological_order(graph_of({})).empty());
}

TEST(TopologicalOrderTest, UndefinedInputThrows)
{
    const std::string error = error_of(graph_of({node("a", {"x", "missing"}, {"y"})}));

    EXPECT_NE(error.find("node 'a'"), std::string::npos) << error;
    EXPECT_NE(error.find("'missing'"), std::string::npos) << error;
}

TEST(TopologicalOrderTest, ValueDefinedTwiceThrows)
{
    EXPECT_NE(error_of(graph_of({node("a", {"x"}, {"h"}), node("b", {"x"}, {"h"})})), "");
    // A node output may not reuse the name of a graph input or initializer either.
    EXPECT_NE(error_of(graph_of({node("a", {"x"}, {"w"})})), "");
}

TEST(TopologicalOrderTest, CycleThrowsAndNamesItsNodes)
{
    const std::string error = error_of(graph_of({node("a", {"x", "hb"}, {"ha"}),
                                                 node("b", {"ha"}, {"hb"}),
                                                 node("c", {"x"}, {"y"})}));

    EXPECT_NE(error.find("cycle"), std::string::npos) << error;
    EXPECT_NE(error.find("node 'a'"), std::string::npos) << error;
    EXPECT_NE(error.find("node 'b'"), std::string::npos) << error;
    EXPECT_EQ(error.find("node 'c'"), std::string::npos) << error;
}

TEST(TopologicalOrderTest, NodeLabelForUnnamedNode)
{
    engine::Node n = node("", {}, {});
    n.op_type = "Gemm";

    EXPECT_EQ(engine::node_label(n, 3), "Gemm node #3");
}
