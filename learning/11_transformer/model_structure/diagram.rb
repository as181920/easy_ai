require "json"
require "open3"
require_relative "gguf"

module ModelStructure
  class Diagram
    attr_reader :labels, :edges

    def initialize(label)
      @labels = { "root" => label }
      @edges = []
    end

    def add(parent, name, label)
      id = "#{parent}/#{name}"
      labels[id] = label
      edges << [parent, id]
      id
    end

    def save_svg(path)
      nodes = labels.map { |id, label| "#{id.to_json} [label=#{label.to_json}];" }
      links = edges.map { |parent, child| "#{parent.to_json} -> #{child.to_json};" }
      dot = ["digraph layers {", "rankdir=LR; graph [bgcolor=white];",
        'node [shape=box style="rounded,filled" fillcolor="#edf5fa" fontname="sans-serif"];',
        'edge [arrowhead=none color="#708090"];', *nodes, *links, "}"].join("\n")
      svg, error, status = Open3.capture3("dot", "-Tsvg", stdin_data: dot)
      raise "Graphviz: #{error}" unless status.success?
      File.write(path, svg)
    end
  end

  def self.easy_ai(model, depth: 3)
    graph = Diagram.new("#{model.class.name.split('::').last}\n#{model.parameter_count} parameters")
    visit = lambda do |parent, mod, remaining|
      return if remaining.zero?
      mod.named_children.each do |name, child|
        id = graph.add(parent, name, "#{name}\n#{child.class.name.split('::').last}")
        visit.call(id, child, remaining - 1)
      end
    end
    visit.call("root", model, depth)
    graph
  end

  # GGML enum values in the selected file. Preserve numeric IDs for other types.
  TYPES = { 0 => "F32", 1 => "F16", 8 => "Q8_0", 12 => "Q4_K", 14 => "Q6_K" }.freeze

  def self.qwen3(header)
    meta = header.metadata
    globals, groups = header.qwen3_tensor_groups
    blocks = groups.size

    graph = Diagram.new("Qwen3 · GGUF\n#{header.tensors.size} tensors · width #{meta.fetch('qwen3.embedding_length')}")
    sample = graph.add("root", "blocks", "#{blocks} decoder blocks · showing block 0\n#{meta.fetch('qwen3.attention.head_count')} query / #{meta.fetch('qwen3.attention.head_count_kv')} KV heads")
    { "root" => globals, sample => groups.fetch(0) }.each do |parent, entries|
      entries.each do |name, (shape, type)|
        graph.add(parent, name, "#{name}\n#{shape.join(' × ')} · #{TYPES.fetch(type) { "GGML #{type}" }}")
      end
    end
    graph
  end
end
