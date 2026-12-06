require_relative "../test_helper"
require_relative "../../../lib/easy_ai"
require_relative "../../11_transformer/model_structure/diagram"
require_relative "../../11_transformer/model_structure/forward"
require "stringio"
require "tmpdir"
require "cgi/escape"

class ModelStructureTest < Minitest::Test
  def test_registered_children_and_depth
    model = EasyAI::Decision::ChoiceModel.new
    graph = ModelStructure.easy_ai(model, depth: 2)

    assert_includes graph.edges, ["root", "root/encoder"]
    assert_includes graph.edges, ["root/encoder", "root/encoder/embedding"]
    refute graph.edges.any? { |parent, _| parent == "root/encoder/blocks" }
  end

  def test_gguf_reads_little_endian_shapes_and_skips_payload
    io = StringIO.new(fixture)
    header = ModelStructure::Gguf.new(io)

    assert_equal "weights", io.read
    assert_equal [[16, 8], 12], header.tensors.fetch("blk.0.attn_q.weight")
    assert_equal 2, header.metadata.fetch("qwen3.block_count")
    graph = ModelStructure.qwen3(header)

    assert_equal "blk.0.attn_q.weight\n16 × 8 · Q4_K", graph.labels.fetch("root/blocks/blk.0.attn_q.weight")
    assert_includes graph.edges, ["root", "root/token_embd.weight"]
  end

  def test_rejects_wrong_magic_incomplete_header_and_missing_blocks
    assert_raises(ArgumentError) { ModelStructure::Gguf.new(StringIO.new("ONNX")) }
    assert_raises(EOFError) { ModelStructure::Gguf.new(StringIO.new(fixture.byteslice(0, 27))) }
    header = ModelStructure::Gguf.new(StringIO.new(fixture(block_count: 3)))
    assert_raises(ArgumentError) { ModelStructure.qwen3(header) }
  end

  def test_svg_contains_expected_nodes_and_connections
    graph = ModelStructure.qwen3(ModelStructure::Gguf.new(StringIO.new(fixture)))
    Dir.mktmpdir do |dir|
      path = File.join(dir, "layers.svg")
      graph.save_svg(path)
      svg = File.read(path)
      titles = svg.scan(%r{<title>(.*?)</title>}).flatten.map { |title| CGI.unescapeHTML(title) }

      assert_includes titles, "root/blocks->root/blocks/blk.0.attn_q.weight"
      refute_includes titles, "root/blocks/blk.1.attn_q.weight"
      assert_includes svg, "<svg"
    end
  end

  def test_separate_encoder_routes_query_and_memory_then_combines_both_pools
    config = EasyAI::Decision::Config.new(model: { score_mode: :matching, position_encoding: :rotary })
    svg, edges = rendered_flow(ModelStructure::Forward.easy_ai(config))

    %w[state->embedding embedding->x options->query query->y qnorm->cross memory->cross
       x->add1 add1->add2 y->add3 add3->add4 memory->state_pool state_pool->match
       add4->pooled pooled->match match->score score->probs].each { |edge| assert_includes edges, edge }
    assert_includes svg, "RoPE on Q and K"
    assert_includes svg, "shared weights"
  end

  def test_linear_candidate_pooling_routes_directly_to_score
    config = EasyAI::Decision::Config.new(model: { pooling: :candidate })
    svg, edges = rendered_flow(ModelStructure::Forward.easy_ai(config))

    assert_includes svg, "answer tokens"
    assert_includes edges, "pooled->score"
    refute_includes edges, "state_pool->match"
    refute_includes svg, "RoPE"
    joint = config.with(model: { encoding_mode: :joint })
    assert_raises(ArgumentError) { ModelStructure::Forward.easy_ai(joint) }
  end

  def test_decoder_fans_out_and_rejoins_at_attention_and_swiglu
    header = ModelStructure::Gguf.new(StringIO.new(fixture))
    svg, edges = rendered_flow(ModelStructure::Forward.qwen3(header))

    %w[norm1->q norm1->k norm1->v q->attn k->attn v->attn attn->add1 x->add1
       norm2->up norm2->gate gate->product up->product product->add2 add1->add2
       add2->final final->head head->logits].each { |edge| assert_includes edges, edge }
    assert_includes svg, "Qwen3 decoder block × 2"
    assert_includes svg, "shared token embedding weights"
    header.tensors["output.weight"] = header.tensors.fetch("token_embd.weight")
    untied, = rendered_flow(ModelStructure::Forward.qwen3(header))

    assert_includes untied, "separate output weights"
  end

  private

    def rendered_flow(graph)
      Dir.mktmpdir do |dir|
        path = File.join(dir, "forward.svg")
        graph.save(path)
        svg = CGI.unescapeHTML(File.read(path))
        # Graphviz ports place arrowheads visually. Compare tensor dependencies by node ID.
        edges = svg.scan(%r{<title>([^<]+->[^<]+)</title>}).flatten.map { |edge| edge.gsub(/:[ew]/, "") }
        [svg, edges]
      end
    end

    def string_field(value)
      [value.bytesize].pack("Q<") + value
    end

    # Hand-built GGUF v3, two blocks and a tokenizer array before numeric fields.
    def fixture(block_count: 2)
      fields = { "qwen3.block_count" => block_count, "qwen3.embedding_length" => 16,
        "qwen3.attention.head_count" => 4, "qwen3.attention.head_count_kv" => 2 }
      names = %w[token_embd.weight blk.0.attn_q.weight blk.0.ffn_up.weight blk.1.attn_q.weight]
      data = +"GGUF"
      data << [3, names.size, fields.size + 2].pack("L<Q<2")
      data << string_field("general.architecture") << [8].pack("L<") << string_field("qwen3")
      data << string_field("tokenizer.ggml.tokens") << [9, 8, 2].pack("L<2Q<") << string_field("yes") << string_field("no")
      fields.each { |key, value| data << string_field(key) << [4, value].pack("L<2") }
      names.each do |name|
        data << string_field(name) << [2, 16, 8, 12, 0].pack("L<Q<2L<Q<")
      end
      data + "weights"
    end
end
