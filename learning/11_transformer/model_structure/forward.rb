require "erb"
require "open3"
require_relative "gguf"

module ModelStructure
  # The forward methods supply the wiring. Checkpoint metadata supplies dimensions.
  class Forward
    def self.easy_ai(config)
      c = config[:model]
      raise ArgumentError, "The Decision flow example uses separate state and candidate encodings" unless c.fetch("encoding_mode") == "separate"

      new("decision", layers: c.fetch("encoder_layers"), width: c.fetch("hidden_size"),
        heads: c.fetch("attention_heads"), interactions: c.fetch("interaction_layers"),
        rotary: c.fetch("position_encoding") == "rotary", embedding_norm: c.fetch("embedding_norm"),
        matching: c.fetch("score_mode") == "matching", candidate_only: c.fetch("pooling") == "candidate")
    end

    def self.qwen3(header)
      meta = header.metadata
      _, groups = header.qwen3_tensor_groups
      new("qwen3", layers: groups.size, width: meta.fetch("qwen3.embedding_length"),
        heads: meta.fetch("qwen3.attention.head_count"), kv_heads: meta.fetch("qwen3.attention.head_count_kv"),
        intermediate: header.tensors.fetch("blk.0.ffn_up.weight").first.fetch(1),
        vocab: header.tensors.fetch("token_embd.weight").first.fetch(1), tied: !header.tensors.key?("output.weight"))
    end

    def initialize(template, **dimensions)
      path = File.join(__dir__, "#{template}.dot.erb")
      @dot = ERB.new(File.read(path), trim_mode: "-").result_with_hash(dimensions)
    end

    def save(path)
      format = File.extname(path).delete_prefix(".")
      raise ArgumentError, "Choose an .svg or .png output file" unless %w[svg png].include?(format)
      bytes, error, status = Open3.capture3("dot", "-T#{format}", stdin_data: @dot, binmode: true)
      raise "Graphviz: #{error}" unless status.success?
      File.binwrite(path, bytes)
    end
  end
end
